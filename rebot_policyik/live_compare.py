"""Interactive two-viewport rendering of the live MuJoCo states."""

import os
from queue import Empty, Queue
import sys
from threading import Thread
import time

import glfw
from gymnasium.envs.mujoco.mujoco_rendering import WindowViewer
import mujoco
import numpy as np

from .comparison_view import TRAIL_COLORS, draw_trail, error_label
from .env import CONTROL_DT, require_display
from .sim_xyz import read_commands


class LiveComparison(WindowViewer):
    def __init__(self, pair, speed):
        require_display()
        self.pair = pair
        self.interval = CONTROL_DT / speed
        self.deadline = 0.0
        super().__init__(pair.pin.env.model, pair.pin.env.data, width=1200, height=730)
        self.cam.lookat[:] = (0.26, 0, 0.28)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.2, 125, -22
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.figure = mujoco.MjvFigure()
        self.figure.title = "TCP error (log10 mm)"
        self.figure.xlabel = "Simulation time (s)"
        self.figure.flg_extend = False
        duration = pair.horizon * CONTROL_DT
        self.figure.range[:] = ((0, duration), (-3, 3))
        self.figure.gridsize[:] = (5, 7)
        self.figure.linename[:3] = (pair.pin.name, pair.policy.name, f"{pair.tolerance_mm:g} mm")
        self.figure.linergb[:2] = [c[:3] for c in TRAIL_COLORS]
        self.figure.linergb[2] = (0.65, 0.65, 0.65)
        self.figure.linepnt[2] = 2
        threshold = np.log10(pair.tolerance_mm)
        self.figure.linedata[2, :4] = (0, threshold, duration, threshold)
        if pair.interactive:
            self.commands = Queue()
            stream = os.fdopen(os.dup(sys.stdin.fileno()), encoding=sys.stdin.encoding or "utf-8")
            Thread(target=read_commands, args=(stream, self.commands), daemon=True).start()
            print("当前/Current TCP (m)", pair.pin.env.tcp.xpos.round(5).tolist(), flush=True)
            if pair.waiting:
                self._prompt()

    def _prompt(self):
        print("基座坐标/Base XYZ (m) · q 关闭/Close > ", end="", flush=True)

    def _input_tick(self):
        try:
            line = self.commands.get_nowait()
        except Empty:
            for arm in self.pair.arms:
                hold = self.pair.episode < 0 or (self.pair.done and not arm.held(self.pair.samples))
                arm.step(record=False, hold=hold)
            return
        if line.lower() in {"q", "exit", "quit"}:
            glfw.set_window_should_close(self.window, True)
            return
        if self.pair.blocked:
            print("检测到接触 / Contact · R 重置/Reset · q 退出/Quit", flush=True)
        else:
            try:
                goal = [float(v) for v in line.split()]
                if len(goal) != 3 or not np.isfinite(goal).all():
                    raise ValueError
            except ValueError:
                print("请输入三个有限坐标 / Enter 3 finite coordinates.", flush=True)
            else:
                self.pair.retarget(goal)
                print("目标/Target XYZ (m)", goal, flush=True)
                return
        self._prompt()

    def _advance(self):
        if self.pair.interactive and self.pair.waiting:
            self._input_tick()
        elif not self.pair.done:
            self.pair.step()
        elif self.pair.interactive:
            self.pair.waiting = True
            if self.pair.blocked:
                print("检测到接触 / Contact · R 重置/Reset · q 退出/Quit", flush=True)
            self._prompt()
        elif self._last_goal() or self.pair.blocked or (self.pair.pin.unreachable and not self.pair.sequence):
            self._paused = True
        else:
            self.pair.next_goal()

    def _last_goal(self):
        return self.pair.episodes is not None and self.pair.episode + 1 >= self.pair.episodes

    def _key_callback(self, window, key, scancode, action, mods):
        if action != glfw.RELEASE:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE:
            if self.pair.done and self._last_goal():
                self.pair.reset(0)
                self._paused = False
            else:
                self._paused = not self._paused
        elif key == glfw.KEY_RIGHT:
            self._paused = True
            self._advance()
        elif key == glfw.KEY_R:
            self.pair.reset(0 if self.pair.sequence else self.pair.episode)
            if self.pair.interactive:
                self._paused = False
                self._prompt()
        elif key == glfw.KEY_N and not self.pair.sequence:
            self.pair.reset(0 if self._last_goal() else self.pair.episode + 1)
        self.deadline = time.monotonic() + self.interval

    def _draw(self):
        width, height = glfw.get_framebuffer_size(self.window)
        if width < 16 or height < 16:
            return
        chart_height = height // 4
        state = "PAUSED" if self._paused else "LIVE"
        t = self.pair.step_number * CONTROL_DT
        glfw.set_window_title(self.window, f"MuJoCo | Seeed IK (XYZ) / {self.pair.policy.name} | {state} | "
                              f"Goal {self.pair.episode + 1} | {t:.2f} s")
        for i, arm in enumerate(self.pair.arms):
            left = i * width // 2
            tile = mujoco.MjrRect(left, chart_height, (i + 1) * width // 2 - left, height - chart_height)
            mujoco.mjv_updateScene(self.model, arm.env.data, self.vopt, self.pert, self.cam,
                                   mujoco.mjtCatBit.mjCAT_ALL, self.scn)
            draw_trail(self.scn, arm.trail, TRAIL_COLORS[i])
            mujoco.mjr_render(tile, self.scn, self.con)
            status = f"Outside {arm.tolerance_mm:g} mm"
            if arm.collision:
                status = "Contact: " + ", ".join(" / ".join(pair) for pair in arm.contacts)
            elif arm.unreachable:
                status = "Outside joint-limited workspace"
            elif arm.hybrid and arm.hybrid.failure:
                status = arm.hybrid.failure
            elif arm.rejected:
                status = "Seeed IK did not converge"
            elif self.pair.waiting:
                status = "Waiting for terminal input"
            elif arm.hybrid:
                if arm.hybrid.phase == "path":
                    status = f"RRT-Connect segment {arm.hybrid.index + 1}/{len(arm.hybrid.waypoints)}"
                else:
                    status = "PolicyIK fine control" if arm.hybrid.phase == "fine" else "Holding position"
            elif arm.entry is not None:
                status = f"Inside {arm.tolerance_mm:g} mm since {arm.entry:.2f} s"
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_SHADOW, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               tile, f"{arm.name}    {error_label(1000*arm.env.error)}\n{status}", "", self.con)
            count = len(arm.errors)
            coords = self.figure.linedata[i, :2*count].reshape(-1, 2)
            coords[:, 0] = np.arange(count) * CONTROL_DT
            coords[:, 1] = np.log10(np.maximum(arm.errors, 0.001))
            self.figure.linepnt[i] = count
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_SHADOW, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                           mujoco.MjrRect(0, chart_height, width, height - chart_height),
                           ("Drag: orbit   Wheel: zoom   Space: pause   Right: step   R: reset   Esc: close"
                            + ("" if self.pair.sequence else "   N: next goal")),
                           "", self.con)
        mujoco.mjr_figure(mujoco.MjrRect(0, 0, width, chart_height), self.figure, self.con)
        glfw.swap_buffers(self.window)

    def run(self):
        self._draw()
        self.deadline = time.monotonic() + self.interval
        while not glfw.window_should_close(self.window):
            glfw.poll_events()
            if glfw.window_should_close(self.window):
                break
            now = time.monotonic()
            # Keep the controller's timestep fixed even when drawing a frame takes longer.
            if not self._paused:
                self.deadline = max(self.deadline, now - 3 * self.interval)
                while self.deadline <= now and not self._paused:
                    self._advance()
                    self.deadline += self.interval
            self._draw()
            delay = 0.1 if self._paused else max(0, self.deadline - time.monotonic())
            if delay:
                glfw.wait_events_timeout(min(delay, 0.1))

    def close(self):
        self.con.free()
        super().close()
