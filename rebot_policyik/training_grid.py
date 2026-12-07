"""Draw synchronized training environments in one MuJoCo window."""

from math import isqrt

import glfw
from gymnasium.envs.mujoco.mujoco_rendering import WindowViewer
import mujoco


class TrainingGrid(WindowViewer):
    def __init__(self, model, num_envs):
        super().__init__(model, mujoco.MjData(model), width=1100, height=740)
        self.cols = isqrt(num_envs - 1) + 1
        self.rows = (num_envs + self.cols - 1) // self.cols
        self.goal_marker = model.body("goal").mocapid[0]
        self.cam.lookat[:] = (0.26, 0, 0.28)
        self.cam.distance = 1.2
        self.cam.azimuth = 125
        self.cam.elevation = -22
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False

    def _key_callback(self, window, key, scancode, action, mods):
        if key == glfw.KEY_ESCAPE and action == glfw.RELEASE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE and action == glfw.RELEASE:
            self._paused = not self._paused

    def draw(self, infos, training_step=None):
        glfw.poll_events()
        while self._paused and not glfw.window_should_close(self.window):
            glfw.wait_events()
        if glfw.window_should_close(self.window):
            return False
        width, height = glfw.get_framebuffer_size(self.window)
        if width < 4 * self.cols or height < 4 * self.rows:
            return True

        title = ("MuJoCo | PolicyIK | XYZ simulation" if training_step is None
                 else f"B601-RS | {len(infos)} arms | PPO step {training_step:,}")
        glfw.set_window_title(self.window, title)
        mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, width, height), 0.12, 0.14, 0.15, 1)
        for index, info in enumerate(infos):
            # MuJoCo viewport coordinates start at the bottom left.
            row, col = divmod(index, self.cols)
            left = col * width // self.cols
            right = (col + 1) * width // self.cols
            top = height - row * height // self.rows
            bottom = height - (row + 1) * height // self.rows
            tile = mujoco.MjrRect(left + 1, bottom + 1, right - left - 2, top - bottom - 2)
            self.data.qpos[:] = info["render_qpos"]
            self.data.mocap_pos[self.goal_marker] = info["goal_xyz"]
            mujoco.mj_forward(self.model, self.data)
            mujoco.mjv_updateScene(self.model, self.data, self.vopt, self.pert, self.cam,
                                   mujoco.mjtCatBit.mjCAT_ALL, self.scn)
            mujoco.mjr_render(tile, self.scn, self.con)
            label = f"Arm {index + 1}    TCP error {1000 * info['distance_m']:.1f} mm"
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_SHADOW, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               tile, label, "", self.con)
        glfw.swap_buffers(self.window)
        return True

    def close(self):
        self.con.free()
        super().close()
