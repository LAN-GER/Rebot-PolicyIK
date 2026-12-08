"""Shared MuJoCo camera and side-by-side frames for the viewer and video export."""

import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from .env import CONTROL_DT

COLORS = ("#f4b36a", "#6ccde3")
BACKGROUND, TEXT, MUTED, GRID = "#101519", "#f1f4f5", "#aebac1", "#354047"


TRAIL_COLORS = [np.array(ImageColor.getrgb(color) + (255,), dtype=np.float32) / 255 for color in COLORS]


def draw_trail(scene, positions, color):
    line = mujoco.mjtGeom.mjGEOM_LINE
    for start, end in zip(positions, positions[1:]):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, line, np.zeros(3), start, np.eye(3).ravel(), color)
        mujoco.mjv_connector(geom, line, 2.5, start, end)
        scene.ngeom += 1


def error_label(mm):
    if mm < 0.001:
        return "< 0.001 mm"
    if mm < 1:
        return f"{mm:.3f} mm"
    return f"{mm:.2f} mm"


class ComparisonView:
    width, height = 1200, 688
    panel_width, panel_height = 600, 318

    def __init__(self, model):
        self.fonts = {size: ImageFont.truetype("NotoSansCJK-Regular.ttc", size, index=2)
                      for size in (15, 17, 21, 24)}
        self.renderer = mujoco.Renderer(model, height=self.panel_height, width=self.panel_width)
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.lookat[:] = (0.26, 0, 0.28)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.2, 125, -22

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.renderer.close()

    def frame(self, pair, speed):
        image = Image.new("RGB", (self.width, self.height), BACKGROUND)
        draw = ImageDraw.Draw(image)
        now = pair.step_number * CONTROL_DT
        draw.text((20, 8), f"reBot B601-{pair.policy.env.arm.upper()}   /   末端位置对照", font=self.fonts[21], fill=TEXT)
        draw.text((1180, 12), f"目标 {pair.episode + 1}/{pair.episodes}     种子 {pair.seed + pair.episode}"
                  f"     仿真 {now:.2f} s     播放 {speed:g}×",
                  font=self.fonts[17], fill=MUTED, anchor="ra")
        draw.rectangle((0, 49, self.width, 103), fill="#0b0e10")
        for i, arm in enumerate(pair.arms):
            x = i * self.panel_width
            self.renderer.update_scene(arm.env.data, camera=self.cam)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            draw_trail(self.renderer.scene, arm.trail, TRAIL_COLORS[i])
            image.paste(Image.fromarray(self.renderer.render()), (x, 104))
            draw.text((x + 20, 56), arm.name, font=self.fonts[24], fill=COLORS[i])
            draw.text((x + self.panel_width - 20, 58), error_label(arm.errors[-1]),
                      font=self.fonts[24], fill=TEXT, anchor="ra")
            if arm.collision:
                status = f"接触终止   {(len(arm.errors) - 1) * CONTROL_DT:.2f} s"
            elif arm.unreachable:
                status = "目标超出关节工作空间"
            elif arm.hybrid and arm.hybrid.failure:
                status = arm.hybrid.failure
            elif arm.rejected:
                status = "Seeed IK 未收敛"
            elif arm.hybrid:
                status = {"path": "沿规划路径运动", "fine": "PolicyIK 末端精调", "hold": "保持位置"}[arm.hybrid.phase]
            elif arm.entry is None:
                status = "0.1 mm 范围外"
            elif pair.done:
                status = f"稳定进入 0.1 mm    {arm.entry:.2f} s"
            else:
                status = f"进入 0.1 mm    {arm.entry:.2f} s     已连续保持 {now - arm.entry:.2f} s"
            draw.text((x + 20, 111), status, font=self.fonts[15], fill=TEXT)
        draw.line((self.panel_width, 49, self.panel_width, 422), fill=GRID)
        self._plot(draw, pair)
        return image

    def _plot(self, draw, pair):
        left, right, top, bottom = 76, 1168, 469, 620
        draw.text((20, 427), "TCP 到目标的距离", font=self.fonts[21], fill=TEXT)
        for x, color, arm in zip((255, 419), COLORS, pair.arms):
            draw.line((x, 445, x + 22, 445), fill=color, width=3)
            draw.text((x + 29, 433), arm.name, font=self.fonts[15], fill=MUTED)
        draw.text((1180, 433), "对数刻度 · 单位 mm", font=self.fonts[15], fill=MUTED, anchor="ra")
        floor = 0.001
        upper = max(3, math.ceil(math.log10(max(1, *(max(a.errors) for a in pair.arms)))))
        def y(mm):
            return bottom - (math.log10(max(floor, mm)) + 3) / (upper + 3) * (bottom - top)

        for exponent in range(-3, upper + 1):
            value = 10.0**exponent
            row = y(value)
            if value == pair.tolerance_mm:
                for x in range(left, right, 12):
                    draw.line((x, row, min(x + 6, right), row), fill="#e4e8ea", width=1)
            else:
                draw.line((left, row, right, row), fill=GRID)
            draw.text((left - 12, row), f"{value:g}", font=self.fonts[15], fill=MUTED, anchor="rm")
        for i in range(5):
            sec = i * pair.horizon * CONTROL_DT / 4
            x = left + i / 4 * (right - left)
            draw.text((x, bottom + 4), f"{sec:g} s", font=self.fonts[15], fill=MUTED, anchor="ma")
        for arm, color in zip(pair.arms, COLORS):
            points = [(left + i / pair.horizon * (right - left), y(err)) for i, err in enumerate(arm.errors)]
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
            x, row = points[-1]
            draw.ellipse((x - 3, row - 3, x + 3, row + 3), fill=color)
        draw.text((20, 651), f"虚线  {pair.tolerance_mm:g} mm 验收线     ·     小于 0.001 mm 的曲线沿底线显示",
                  font=self.fonts[15], fill=MUTED)
        goal = pair.policy.env.goal * 1000
        draw.text((1180, 651), f"目标 XYZ  ({goal[0]:.1f}, {goal[1]:.1f}, {goal[2]:.1f}) mm",
                  font=self.fonts[15], fill=MUTED, anchor="ra")


def write_video(path, pair, view, speed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".compare-") as folder:
        temp = Path(folder) / "recording.mp4"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{view.width}x{view.height}",
                   "-framerate", f"{speed / CONTROL_DT:.8g}", "-i", "pipe:0",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(temp)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for i in range(pair.episodes):
                    if i:
                        pair.reset(i)
                    while True:
                        encoder.stdin.write(view.frame(pair, speed).tobytes())
                        if pair.done:
                            break
                        pair.step()
            finally:
                encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the comparison")
        # Publish only the complete recording, without replacing another process's file.
        path.hardlink_to(temp)
    print(f"已保存 / Saved · {path}")
