"""Optional end-effector H30MINI (Yesense YIS 0x59 0x53) IMU vibration diagnostic,
dual-arm (B601-RS / B601-DM) A/B verifier, and graphical report generator.

Zero external serial dependency (uses Linux termios directly, passive read-only port
probing so Damiao USB-CAN serial bridges are never disturbed). No runtime SDK dependency.

Examples:
  # 1. Check H30MINI IMU connectivity and stationary noise floor (does not move arm)
  .venv-hardware/bin/python tools/imu_vibration_diag.py --check-imu

  # 2. Capture Example 10 linear Y move (0.3,0.3,0.3) <-> lin (0.3,-0.3,0.3) + graphical report
  .venv-hardware/bin/python tools/imu_vibration_diag.py --run-lin-y --config rebotarm_rs.yaml --out-dir /tmp/rs_lin

  # 3. Run controlled in-memory A/B verification (RS or DM)
  .venv-hardware/bin/python tools/imu_vibration_diag.py --run-lin-ab --config rebotarm_rs.yaml --out-dir /tmp/rs_ab
  .venv-hardware/bin/python tools/imu_vibration_diag.py --run-lin-ab --config rebotarm_dm.yaml --out-dir /tmp/dm_ab

  # 4. Generate graphical Before vs After comparison from two saved CSVs
  .venv-hardware/bin/python tools/imu_vibration_diag.py --report before.csv after.csv --config rebotarm_rs.yaml --out-dir /tmp/cmp
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import glob
import importlib.util
from math import radians
import os
from pathlib import Path
import select
import struct
import sys
import termios
from threading import Event, Lock, Thread
from time import monotonic, sleep

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


BAUD_MAP = {
    115200: termios.B115200,
    230400: termios.B230400,
    460800: termios.B460800,
    921600: termios.B921600,
}


def parse_yesense_stream(buf: bytearray) -> list[dict]:
    """Extract all valid Yesense YIS (0x59 0x53) frames with Fletcher-16 checksum from ``buf`` in place."""
    frames = []
    i = 0
    n = len(buf)
    while i + 7 <= n:
        if buf[i] != 0x59 or buf[i + 1] != 0x53:
            i += 1
            continue
        plen = buf[i + 4]
        tot = 5 + plen + 2
        if i + tot > n:
            break
        pkt = buf[i : i + tot]
        ck1 = ck2 = 0
        for b in pkt[2:-2]:
            ck1 = (ck1 + b) & 0xFF
            ck2 = (ck2 + ck1) & 0xFF
        if ck1 != pkt[-2] or ck2 != pkt[-1]:
            i += 2
            continue
        tid = struct.unpack_from("<H", pkt, 2)[0]
        pay = pkt[5 : 5 + plen]
        sample = dict(
            tid=tid,
            ax=float("nan"), ay=float("nan"), az=float("nan"),
            gx=float("nan"), gy=float("nan"), gz=float("nan"),
            roll=float("nan"), pitch=float("nan"), yaw=float("nan"),
        )
        p = 0
        while p + 2 <= len(pay):
            did, dlen = pay[p], pay[p + 1]
            if p + 2 + dlen > len(pay):
                break
            chunk = pay[p + 2 : p + 2 + dlen]
            if did == 0x10 and dlen == 12:
                ax, ay, az = struct.unpack("<iii", chunk)
                sample["ax"], sample["ay"], sample["az"] = ax * 1e-6, ay * 1e-6, az * 1e-6
            elif did == 0x20 and dlen == 12:
                gx, gy, gz = struct.unpack("<iii", chunk)
                sample["gx"], sample["gy"], sample["gz"] = gx * 1e-6, gy * 1e-6, gz * 1e-6
            elif did == 0x40 and dlen == 12:
                pitch, roll, yaw = struct.unpack("<iii", chunk)
                sample["pitch"], sample["roll"], sample["yaw"] = pitch * 1e-6, roll * 1e-6, yaw * 1e-6
            p += 2 + dlen
        frames.append(sample)
        i += tot
    if i > 0:
        del buf[:i]
    return frames


def _crc16_hipnuc(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def parse_hipnuc_stream(buf: bytearray) -> list[dict]:
    """Extract all valid HiPNUC / N300PRO (0x5A 0xA5, tag 0x91) frames with CRC16-CCITT from ``buf`` in place."""
    frames = []
    i = 0
    n = len(buf)
    g0 = 9.80665
    while i + 6 <= n:
        if buf[i] != 0x5A or buf[i + 1] != 0xA5:
            i += 1
            continue
        plen = struct.unpack_from("<H", buf, i + 2)[0]
        if plen > 256:
            i += 2
            continue
        tot = 6 + plen
        if i + tot > n:
            break
        crc_rx = struct.unpack_from("<H", buf, i + 4)[0]
        crc_calc = _crc16_hipnuc(bytes(buf[i : i + 4]) + bytes(buf[i + 6 : i + tot]))
        if crc_calc != crc_rx:
            i += 2
            continue
        pay = bytes(buf[i + 6 : i + tot])
        if len(pay) >= 60 and pay[0] == 0x91:
            sys_ms = struct.unpack_from("<I", pay, 8)[0]
            ax_g, ay_g, az_g = struct.unpack_from("<3f", pay, 12)
            gx, gy, gz = struct.unpack_from("<3f", pay, 24)
            roll, pitch, yaw = struct.unpack_from("<3f", pay, 48)
            frames.append(dict(
                tid=sys_ms & 0xFFFF,
                ax=ax_g * g0, ay=ay_g * g0, az=az_g * g0,
                gx=gx, gy=gy, gz=gz,
                roll=roll, pitch=pitch, yaw=yaw,
            ))
        i += tot
    if i > 0:
        del buf[:i]
    return frames


def parse_imu_stream(buf: bytearray, protocol: str) -> list[dict]:
    if protocol == "hipnuc":
        return parse_hipnuc_stream(buf)
    return parse_yesense_stream(buf)


def _open_serial_readonly(port: str, baud: int) -> int:
    if baud not in BAUD_MAP:
        raise ValueError(f"Unsupported baud rate: {baud} (choose from {sorted(BAUD_MAP)})")
    # Use O_RDWR (writing zero bytes) so USB-CDC chips like CH343 honor TIOCMBIS DTR/RTS.
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    bc = BAUD_MAP[baud]
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | bc
    attrs[3] = 0
    attrs[4] = bc
    attrs[5] = bc
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    try:
        fcntl.ioctl(fd, termios.TIOCMBIS, struct.pack("I", termios.TIOCM_DTR | termios.TIOCM_RTS))
    except OSError:
        pass
    termios.tcflush(fd, termios.TCIFLUSH)
    return fd


def probe_imu_port(port: str, baud: int = 0) -> tuple[str, int] | None:
    """Passively sniff ``port`` (read-only, zero bytes written) for Yesense (0x59 0x53) or HiPNUC (0x5A 0xA5)."""
    candidates = [baud] if baud else [460800, 115200, 921600, 230400]
    for b in candidates:
        try:
            fd = _open_serial_readonly(port, b)
        except OSError:
            return None
        try:
            buf_y = bytearray()
            buf_h = bytearray()
            good_y = good_h = 0
            t0 = monotonic()
            while monotonic() - t0 < 0.30:
                r, _, _ = select.select([fd], [], [], 0.05)
                if r:
                    chunk = os.read(fd, 4096)
                    if chunk:
                        buf_y.extend(chunk)
                        buf_h.extend(chunk)
                        good_y += len(parse_yesense_stream(buf_y))
                        good_h += len(parse_hipnuc_stream(buf_h))
                        if good_y >= 3:
                            return "yesense", b
                        if good_h >= 3:
                            return "hipnuc", b
        except OSError:
            pass
        finally:
            os.close(fd)
    return None


def detect_imu_port(requested: str = "auto", baud: int = 0, exclude_ports: set[str] | None = None) -> tuple[str, str, int]:
    """Resolve H30MINI (Yesense) or N300PRO (HiPNUC) port, protocol & baud without disturbing other serial devices."""
    excluded = exclude_ports or set()
    if requested and requested != "auto":
        found = probe_imu_port(requested, baud=baud)
        if found is None:
            raise RuntimeError(f"在 {requested} 未检测到 Yesense (0x59 0x53) 或 HiPNUC/N300PRO (0x5A 0xA5) 数据帧。")
        return requested, found[0], found[1]
    candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    for dev in candidates:
        if dev in excluded:
            continue
        found = probe_imu_port(dev, baud=baud)
        if found is not None:
            return dev, found[0], found[1]
    raise RuntimeError(
        f"未在 {candidates} 中检测到 Yesense/HiPNUC IMU 数据帧。\n"
        "请检查 IMU USB 连接与供电，或用 --imu-port 显式指定端口。"
    )


def resolve_dm_arm_channel(imu_port: str, configured_channel: str, override: str | None = None) -> str:
    """If DM arm channel collides with the detected H30MINI IMU port, pick the other /dev/ttyACM*."""
    if override:
        return override
    if configured_channel != imu_port:
        return configured_channel
    others = [p for p in sorted(glob.glob("/dev/ttyACM*")) if p != imu_port]
    if len(others) == 1:
        return others[0]
    raise RuntimeError(
        f"H30MINI IMU 占用了 {imu_port}，与 DM 配置串口冲突，且候选串口为 {others}；请用 --arm-channel 指定 DM 串口。"
    )


class H30MiniReader:
    """Background Linux termios read-only reader for Yesense H30MINI IMU."""

    def __init__(self, port: str = "auto", baud: int = 0, exclude_ports: set[str] | None = None):
        self.requested_port = port
        self.requested_baud = baud
        self.exclude_ports = exclude_ports or set()
        self.port: str = ""
        self.protocol: str = "yesense"
        self.active_baud: int = 0
        self._fd: int | None = None
        self._stop = Event()
        self._lock = Lock()
        self._thread: Thread | None = None
        self._samples: list[tuple[float, dict]] = []
        self._latest: tuple[float, dict] | None = None

    def start(self):
        self.port, self.protocol, self.active_baud = detect_imu_port(
            self.requested_port, baud=self.requested_baud, exclude_ports=self.exclude_ports
        )
        self._fd = _open_serial_readonly(self.port, self.active_baud)
        self._stop.clear()
        self._samples.clear()
        self._thread = Thread(target=self._run, name="imu-reader", daemon=True)
        self._thread.start()

    def _run(self):
        buf = bytearray()
        fd = self._fd
        while not self._stop.is_set() and fd is not None:
            try:
                r, _, _ = select.select([fd], [], [], 0.02)
                if not r:
                    continue
                chunk = os.read(fd, 4096)
                if not chunk:
                    continue
                now = monotonic()
                buf.extend(chunk)
                parsed = parse_imu_stream(buf, self.protocol)
                if parsed:
                    with self._lock:
                        for item in parsed:
                            self._samples.append((now, item))
                            self._latest = (now, item)
            except OSError:
                sleep(0.01)

    def latest_sample(self) -> tuple[float, dict] | None:
        with self._lock:
            return self._latest

    def clear_samples(self):
        with self._lock:
            self._samples.clear()

    def pop_samples(self) -> list[tuple[float, dict]]:
        with self._lock:
            out = list(self._samples)
            self._samples.clear()
            return out

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def check_imu(port: str, baud: int, duration_s: float = 2.0) -> int:
    reader = H30MiniReader(port=port, baud=baud)
    reader.start()
    try:
        sleep(duration_s)
        samples = reader.pop_samples()
    finally:
        reader.stop()
    if len(samples) < 10:
        print(f"采样本数不足: {len(samples)}")
        return 1
    ts = np.array([t for t, _ in samples])
    dt = ts[-1] - ts[0]
    acc = np.array([[s["ax"], s["ay"], s["az"]] for _, s in samples])
    gyr = np.array([[s["gx"], s["gy"], s["gz"]] for _, s in samples])
    gnorm = np.linalg.norm(acc, axis=1)
    print(f"IMU OK ({reader.protocol}) · port={reader.port} · baud={reader.active_baud} · samples={len(samples)} ({len(samples)/max(dt,1e-6):.1f} Hz)")
    print(f"  静止重力模长 / Gravity norm : {np.nanmean(gnorm):.4f} ± {np.nanstd(gnorm):.4f} m/s²")
    print(f"  静止加速度噪底 / Accel std  : {[round(x,4) for x in np.nanstd(acc, axis=0)]} m/s²")
    print(f"  静止角速度噪底 / Gyro std   : {[round(x,4) for x in np.nanstd(gyr, axis=0)]} °/s")
    return 0


def _save_synced_csv(out_path: Path, imu_rows: list[tuple[float, dict]], arm_rows: list[tuple]):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not imu_rows or not arm_rows:
        raise RuntimeError(f"Empty capture for {out_path.name}: imu={len(imu_rows)}, arm={len(arm_rows)}")
    t0 = min(imu_rows[0][0], arm_rows[0][0])
    t_arm = np.array([r[0] - t0 for r in arm_rows], dtype=float)
    arm_mat = np.array([r[2:] for r in arm_rows], dtype=float)
    arm_steps = [r[1] for r in arm_rows]
    header = (
        ["t_s", "step", "ax", "ay", "az", "gx", "gy", "gz", "imu_roll", "imu_pitch", "imu_yaw"]
        + [f"q_ref_{i}" for i in range(1, 7)]
        + [f"q_meas_{i}" for i in range(1, 7)]
        + [f"dq_{i}" for i in range(1, 7)]
        + [f"tau_{i}" for i in range(1, 7)]
    )
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        idx = 0
        n_arm = len(t_arm)
        for ti_raw, s in imu_rows:
            ti = ti_raw - t0
            while idx + 1 < n_arm and t_arm[idx + 1] <= ti:
                idx += 1
            interp_vals = [float(np.interp(ti, t_arm, arm_mat[:, c])) for c in range(arm_mat.shape[1])]
            w.writerow([
                f"{ti:.6f}", arm_steps[idx],
                f"{s['ax']:.6f}", f"{s['ay']:.6f}", f"{s['az']:.6f}",
                f"{s['gx']:.6f}", f"{s['gy']:.6f}", f"{s['gz']:.6f}",
                f"{s['roll']:.5f}", f"{s['pitch']:.5f}", f"{s['yaw']:.5f}",
                *[f"{v:.6f}" for v in interp_vals],
            ])
    print(f"  已保存同步数据 / Saved {out_path.name}: {len(imu_rows)} IMU frames + {len(arm_rows)} arm frames", flush=True)


def _record_with_imu(policy, imu: H30MiniReader, out_path: Path, actions_fn):
    arm_rows = []
    active_step = ["INIT"]
    stop_arm = Event()

    def _arm_sampler():
        while not stop_arm.is_set():
            try:
                with policy._changed:
                    if policy._ready:
                        now = monotonic()
                        qr = policy._policy.reference.copy()
                        qm = policy._previous_q.copy()
                        vel = (policy._velocity if policy._motor_velocity is None else policy._motor_velocity).copy()
                        tau = policy._bus.torques.copy()
                        arm_rows.append((now, active_step[0], *qr, *qm, *vel, *tau))
            except Exception:
                pass
            stop_arm.wait(0.005)

    imu.clear_samples()
    th = Thread(target=_arm_sampler, daemon=True)
    th.start()
    try:
        actions_fn(active_step)
    finally:
        stop_arm.set()
        th.join(timeout=1.0)
    imu_rows = imu.pop_samples()
    _save_synced_csv(out_path, imu_rows, arm_rows)


def _init_arm_and_imu(config_name: str, imu_port: str, baud: int, arm_channel: str | None):
    from rebot_policyik_sdk.actuator import RebotArm
    from rebot_policyik_sdk.cli import quiet_planner
    from rebot_policyik_sdk.hardware_config import load_config

    quiet_planner()
    cfg_peek = load_config(config_name)
    exclude = {arm_channel} if arm_channel else set()
    imu = H30MiniReader(port=imu_port, baud=baud, exclude_ports=exclude)
    imu.start()
    print(f"IMU 已连接 / Connected ({imu.protocol}): {imu.port} @ {imu.active_baud} bps", flush=True)

    arm = RebotArm(config_name, max_joint_speed=radians(40.0), max_fine_speed=radians(5.0), max_home_speed=radians(45.0))
    policy = arm.policy
    if cfg_peek.arm == "dm":
        resolved_ch = resolve_dm_arm_channel(imu.port, cfg_peek.channel, override=arm_channel)
        if resolved_ch != policy._bus.channel:
            print(f"自动切换 DM 串口避开 IMU: {policy._bus.channel} -> {resolved_ch}", flush=True)
            policy._bus.channel = resolved_ch
    return arm, policy, imu


def run_lin_y_capture(config_name: str, imu_port: str, baud: int, arm_channel: str | None, out_dir: Path) -> Path:
    from rebot_policyik_sdk.console import print_device, run_console_session

    arm, policy, imu = _init_arm_and_imu(config_name, imu_port, baud, arm_channel)
    print_device(policy)
    out_csv = out_dir / f"{policy.hardware_config.arm}_lin_y.csv"

    def _session():
        try:
            with policy:
                print("\n移动到起点 (0.3, 0.3, 0.3, 0, 0, 0)...", flush=True)
                if not policy.move_to_pose(0.3, 0.3, 0.3, 0.0, 0.0, 0.0, tolerance=0.001, timeout=25.0):
                    raise RuntimeError("未能到达起点 (0.3, 0.3, 0.3)")

                def _actions(active_step):
                    active_step[0] = "STATIC_START"
                    sleep(0.8)
                    for step_lbl, y_goal in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
                        print(f"执行 lin 0.3 {y_goal:+.1f} 0.3 0 0 0 ({step_lbl})...", flush=True)
                        active_step[0] = step_lbl
                        diag = {}
                        if not policy.move_linear_pose(0.3, y_goal, 0.3, 0.0, 0.0, 0.0, tolerance=0.001, timeout=30.0, diagnostics=diag):
                            raise RuntimeError(f"{step_lbl} 未完成")
                        print(f"  {step_lbl} 完成 · {diag.get('elapsed_s', 0):.2f}s · pos_err={diag.get('position_error_mm', 0):.2f}mm", flush=True)
                        active_step[0] = "STATIC_MID" if step_lbl == "LIN_FWD" else "STATIC_END"
                        sleep(0.8)

                _record_with_imu(policy, imu, out_csv, _actions)
        finally:
            imu.stop()

    run_console_session(policy, _session)
    return out_csv


def run_full_audit(config_name: str, imu_port: str, baud: int, arm_channel: str | None, out_dir: Path) -> Path:
    """Capture synchronized 200 Hz IMU + 6-axis telemetry across Example 10 lin Y,
    Example 11 (X/Y/Z/ROLL/PITCH/YAW), and Example 12 (CONE) in one pass for calibration audit."""
    import pinocchio as pin
    from rebot_policyik_sdk.console import print_device, run_console_session

    spec11 = importlib.util.spec_from_file_location("ex11", REPO_ROOT / "examples/11_tcp_6axis_sweep.py")
    ex11 = importlib.util.module_from_spec(spec11); spec11.loader.exec_module(ex11)
    spec12 = importlib.util.spec_from_file_location("ex12", REPO_ROOT / "examples/12_tcp_point_orbit.py")
    ex12 = importlib.util.module_from_spec(spec12); spec12.loader.exec_module(ex12)

    arm, policy, imu = _init_arm_and_imu(config_name, imu_port, baud, arm_channel)
    print_device(policy)
    out_csv = out_dir / f"{policy.hardware_config.arm}_full_audit.csv"

    def _session():
        try:
            with policy:
                def _actions(active_step):
                    # 1. Example 10 lin Y: (0.3, 0.3, 0.3, 0,0,0) <-> (0.3, -0.3, 0.3, 0,0,0)
                    print("\n[1/3] 移动到 (0.3, 0.3, 0.3, 0, 0, 0) 并采集 lin Y...", flush=True)
                    active_step[0] = "TO_LIN_START"
                    if not policy.move_to_pose(0.3, 0.3, 0.3, 0.0, 0.0, 0.0, tolerance=0.002, timeout=25.0):
                        raise RuntimeError("未能到达 lin 起点")
                    active_step[0] = "STATIC"
                    sleep(0.6)
                    for lbl, yg in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
                        print(f"  执行 {lbl}...", flush=True)
                        active_step[0] = lbl
                        if not policy.move_linear_pose(0.3, yg, 0.3, 0.0, 0.0, 0.0, tolerance=0.002, timeout=30.0):
                            raise RuntimeError(f"{lbl} 未完成")
                        active_step[0] = "SETTLE"
                        sleep(0.3)

                    # 2. Example 11: 6-axis sweep at (0.3, 0.0, 0.4, 0,0,0), 1 repeat per axis
                    print("\n[2/3] 移动到示例 11 中心点 (0.3, 0.0, 0.4) 并采集六轴往复...", flush=True)
                    active_step[0] = "TO_EX11"
                    if not policy.move_to_pose(0.3, 0.0, 0.4, 0.0, 0.0, 0.0, tolerance=0.002, timeout=25.0):
                        raise RuntimeError("未能到达示例 11 中心点")
                    q11 = policy._policy.reference.copy()
                    xyz11, rot11, _ = policy._policy.fk(q11)
                    rpy11 = tuple(float(v) for v in pin.rpy.matrixToRpy(rot11))
                    trajs11 = ex11._build_axis_trajectories(
                        policy._policy, policy._geometry, q11, tuple(float(v) for v in xyz11), rpy11,
                        0.10, (radians(50.0), radians(35.0), radians(40.0)),
                        ("x", "y", "z", "roll", "pitch", "yaw"), repeats=1,
                    )
                    for lbl, knots in trajs11:
                        step_name = f"EX11_{lbl.split('×')[0]}"
                        print(f"  执行 {step_name}...", flush=True)
                        active_step[0] = step_name
                        if not policy.follow_joint_trajectory(knots, speed=radians(45.0), timeout=35.0):
                            raise RuntimeError(f"{step_name} 未完成")
                        active_step[0] = "SETTLE"
                        sleep(0.25)

                    # 3. Example 12: TCP point orbit CONE at (0.3, 0.0, 0.3), pitch 25°
                    print("\n[3/3] 移动到示例 12 中心点 (0.3, 0.0, 0.3, pitch 25°) 并采集 CONE...", flush=True)
                    active_step[0] = "TO_EX12"
                    if not policy.move_to_pose(0.3, 0.0, 0.3, 0.0, radians(25.0), 0.0, tolerance=0.002, timeout=25.0):
                        raise RuntimeError("未能到达示例 12 中心点")
                    q12 = policy._policy.reference.copy()
                    xyz12, rot12, _ = policy._policy.fk(q12)
                    rpy12 = tuple(float(v) for v in pin.rpy.matrixToRpy(rot12))
                    trajs12 = ex12._build_trajectories(
                        policy._policy, policy._geometry, q12, tuple(float(v) for v in xyz12), rpy12,
                        mode="pivot", tilt_rad=radians(25.0), roll_rad=radians(50.0),
                        radius=0.06, samples_per_loop=72, loops=1,
                    )
                    for lbl, knots in trajs12[:1]:  # CONE
                        step_name = f"EX12_{lbl.split('×')[0]}"
                        print(f"  执行 {step_name}...", flush=True)
                        active_step[0] = step_name
                        if not policy.follow_joint_trajectory(knots, speed=radians(45.0), timeout=40.0):
                            raise RuntimeError(f"{step_name} 未完成")
                        active_step[0] = "SETTLE"
                        sleep(0.3)

                _record_with_imu(policy, imu, out_csv, _actions)
        finally:
            imu.stop()

    run_console_session(policy, _session)
    return out_csv


def analyze_full_audit(csv_path: Path, config_name: str) -> int:
    """Rank IMU vibration across lin Y + Example 11 + Example 12 AND audit RNEA gravity/friction/ripple residuals."""
    import pinocchio as pin
    from scipy.signal import welch
    from rebot_policyik_sdk.actuator import RebotArm

    cap = load_capture(csv_path, config_name)
    fs = cap["fs"]
    arm = RebotArm(config_name)
    pol = arm.policy._policy
    dyn_model = pin.buildModelFromUrdf(str(arm.policy.hardware_config.gravity_urdf))
    dyn_data = dyn_model.createData()

    step_order = [
        "STATIC", "LIN_FWD", "LIN_BACK",
        "EX11_X", "EX11_Y", "EX11_Z", "EX11_ROLL", "EX11_PITCH", "EX11_YAW",
        "EX12_CONE",
    ]
    print(f"\n================ 全场景 IMU 抖动体检 ({csv_path.name}) ================\n")
    print(f"{'工况':<12} | {'acc 1.5-5.5':>11} {'acc 5.5-15':>10} {'acc 15-45':>9} | {'gyr 1.5-5.5':>11} {'gyr 5.5-15':>10} | {'IMU/ENC':>7} | {'主峰 Hz':>7}")
    print("-" * 92)
    for lbl in step_order:
        m = cap["steps"] == lbl
        if np.sum(m) < 40:
            continue
        acc, gyr, om = cap["acc"][m], cap["gyr"][m], cap["omega_enc"][m]
        a1 = _band_rms_3d(acc, fs, 1.5, 5.5)
        a2 = _band_rms_3d(acc, fs, 5.5, 15.0)
        a3 = _band_rms_3d(acc, fs, 15.0, 45.0)
        g1 = _band_rms_3d(gyr, fs, 1.5, 5.5)
        g2 = _band_rms_3d(gyr, fs, 5.5, 15.0)
        e1 = _band_rms_3d(om, fs, 1.5, 5.5)
        gn = np.linalg.norm(gyr - np.mean(gyr, axis=0), axis=1)
        f, p = welch(gn, fs=fs, nperseg=min(512, len(gn)))
        mf = (f >= 1.5) & (f <= 20.0)
        pk = float(f[mf][np.argmax(p[mf])]) if np.any(mf) else 0.0
        print(f"{lbl:<12} | {a1:11.3f} {a2:10.3f} {a3:9.3f} | {g1:11.2f} {g2:10.2f} | {g1/max(e1,1e-6):6.2f}x | {pk:7.2f}")

    # Calibration health audit: tau_meas - g(q) vs velocity across ALL moving samples
    print("\n================ 动力学与摩擦标定健康度体检 (tau_meas - g_URDF(q)) ================")
    mv_all = np.isin(cap["steps"], step_order[1:])
    qm = cap["q_meas"][mv_all]
    dq = cap["dq_clean"][mv_all]
    tau = cap["tau"][mv_all]
    g_arr = np.zeros_like(tau)
    for k in range(len(qm)):
        qf = pin.neutral(dyn_model); qf[:6] = qm[k]
        g_arr[k] = pin.computeGeneralizedGravity(dyn_model, dyn_data, qf)[:6]
    res = tau - g_arr
    fc_urdf = np.asarray(dyn_model.friction[:6], dtype=float)
    fscale = arm.policy.hardware_config.friction_scale
    fscale_vec = np.full(6, float(fscale)) if isinstance(fscale, (int, float)) else np.asarray(fscale, dtype=float)
    for j in range(6):
        pos = dq[:, j] > np.deg2rad(4.0)
        neg = dq[:, j] < -np.deg2rad(4.0)
        if pos.sum() >= 20 and neg.sum() >= 20:
            mp, mn = float(np.median(res[pos, j])), float(np.median(res[neg, j]))
            grav_bias = 0.5 * (mp + mn)
            fc_real = 0.5 * (mp - mn)
            fc_ff = float(fc_urdf[j] * fscale_vec[j])
            print(
                f"  J{j+1}: 重力/偏置残差={grav_bias:+.3f} Nm | 实测库仑摩擦={fc_real:.3f} Nm | "
                f"当前前馈={fc_ff:.3f} Nm (URDF={fc_urdf[j]:.3f}×{fscale_vec[j]:.2f}) | 差值={fc_real - fc_ff:+.3f} Nm"
            )
    return 0


def run_ex11_x_ab(config_name: str, imu_port: str, baud: int, arm_channel: str | None, out_dir: Path):
    """45-second A/B on EX11_X zero-gravity backlash crossing (accel limit & ZVD shaper)."""
    import pinocchio as pin
    import rebot_policyik_sdk.controller as ctrl_mod
    import rebot_policyik_sdk.motion as mot_mod
    from rebot_policyik_sdk.console import print_device, run_console_session

    spec11 = importlib.util.spec_from_file_location("ex11", REPO_ROOT / "examples/11_tcp_6axis_sweep.py")
    ex11 = importlib.util.module_from_spec(spec11); spec11.loader.exec_module(ex11)

    arm, policy, imu = _init_arm_and_imu(config_name, imu_port, baud, arm_channel)
    print_device(policy)
    cfg = policy.hardware_config

    def _session():
        orig_acc = mot_mod.MAX_JOINT_ACCEL
        orig_tsh = ctrl_mod.DEFAULT_TRAJ_SHAPER
        try:
            with policy:
                print("\n移动到示例 11 中心点 (0.3, 0.0, 0.4)...", flush=True)
                if not policy.move_to_pose(0.3, 0.0, 0.4, 0.0, 0.0, 0.0, tolerance=0.002, timeout=25.0):
                    raise RuntimeError("未能到达中心点")
                q11 = policy._policy.reference.copy()
                xyz11, rot11, _ = policy._policy.fk(q11)
                rpy11 = tuple(float(v) for v in pin.rpy.matrixToRpy(rot11))
                trajs = ex11._build_axis_trajectories(
                    policy._policy, policy._geometry, q11, tuple(float(v) for v in xyz11), rpy11,
                    0.10, (radians(50.0), radians(35.0), radians(40.0)), ("x",), repeats=2,
                )
                knots_x = trajs[0][1]

                cases = [
                    ("X0_baseline", orig_acc, None),
                    ("X1_zvd_6hz", orig_acc, mot_mod.make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)),
                    ("X2_acc07_zvd", 0.70, mot_mod.make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)),
                    ("X3_acc045_zvd", 0.45, mot_mod.make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)),
                ]
                for tag, acc_lim, shaper in cases:
                    mot_mod.MAX_JOINT_ACCEL = acc_lim
                    ctrl_mod.DEFAULT_TRAJ_SHAPER = shaper
                    print(f"\n=== 执行 EX11_X 组 / Running {tag} (max_accel={acc_lim:.2f} rad/s²) ===", flush=True)
                    def _run_x(active_step):
                        active_step[0] = "STATIC"
                        sleep(0.4)
                        active_step[0] = "EX11_X"
                        if not policy.follow_joint_trajectory(knots_x, speed=radians(45.0), timeout=30.0):
                            raise RuntimeError(f"{tag} 未完成")
                        active_step[0] = "SETTLE"
                        sleep(0.3)
                    _record_with_imu(policy, imu, out_dir / f"{tag}.csv", _run_x)
        finally:
            mot_mod.MAX_JOINT_ACCEL = orig_acc
            ctrl_mod.DEFAULT_TRAJ_SHAPER = orig_tsh
            imu.stop()

    run_console_session(policy, _session)
    # Print concise comparison table
    print(f"\n================ EX11_X 过零重力撞齿隙对比 ({out_dir}) ================")
    base_vals = None
    for p in sorted(out_dir.glob("X*.csv")):
        cap = load_capture(p, config_name)
        m = cap["steps"] == "EX11_X"
        fs = cap["fs"]
        acc, gyr = cap["acc"][m], cap["gyr"][m]
        a1 = _band_rms_3d(acc, fs, 1.5, 5.5)
        a2 = _band_rms_3d(acc, fs, 5.5, 15.0)
        g1 = _band_rms_3d(gyr, fs, 1.5, 5.5)
        g2 = _band_rms_3d(gyr, fs, 5.5, 15.0)
        g_pk = float(np.max(np.abs(_bandpass(gyr, fs, 1.5, 15.0))))
        dur = float(np.sum(m) / fs)
        if base_vals is None:
            base_vals = (a1, g1, g_pk)
        da = (a1 / base_vals[0] - 1.0) * 100.0
        dg = (g1 / base_vals[1] - 1.0) * 100.0
        dp = (g_pk / base_vals[2] - 1.0) * 100.0
        print(
            f"  {p.stem:<15} (dur={dur:4.1f}s) | 1.5-5.5Hz acc={a1:.3f} ({da:+5.1f}%) gyr={g1:.2f}°/s ({dg:+5.1f}%) | "
            f"5.5-15Hz acc={a2:.3f} gyr={g2:.2f} | peak_gyr={g_pk:5.1f}°/s ({dp:+5.1f}%)"
        )


def run_lin_ab_session(config_name: str, imu_port: str, baud: int, arm_channel: str | None,
                       out_dir: Path, groups: list[str] | None = None, with_sweep: bool = True):
    """Run controlled in-memory A/B comparison for RS or DM linear Y (and optional RS X×2/PITCH×2 guard)."""
    import pinocchio as pin
    import rebot_policyik_sdk.controller as ctrl_mod
    import rebot_policyik_sdk.rs_tracking as rst_mod
    from rebot_policyik_sdk.console import print_device, run_console_session

    arm, policy, imu = _init_arm_and_imu(config_name, imu_port, baud, arm_channel)
    cfg = policy.hardware_config
    print_device(policy)

    if groups is None:
        if cfg.arm == "rs":
            groups = ["L0_before", "L1_midpath_hf26", "L2_plus_rscale", "L3_plus_j5_stiff"]
        else:
            groups = ["D0_before", "D1_midpath_fric", "D2_plus_j5_stiff", "D3_plus_j4_j5"]

    orig_kp = [float(j.kp) for j in cfg.joints]
    orig_kd = [float(j.kd) for j in cfg.joints]
    orig_fscale = cfg.friction_scale
    orig_rscale = cfg.ripple_scale
    orig_rlead = cfg.ripple_lead_s
    orig_cutoff = rst_mod.RIPPLE_HF_CUTOFF_HZ
    orig_fric_smooth = rst_mod.FRICTION_SMOOTH_SPEED
    orig_midpath_fn = ctrl_mod._midpath_friction_accel
    orig_shaper = ctrl_mod.DEFAULT_LINEAR_SHAPER
    orig_lin_param = ctrl_mod.DEFAULT_LINEAR_PARAM
    orig_dm_ki = ctrl_mod.DM_KI.copy()
    orig_dm_ki_static = ctrl_mod.DM_KI_STATIC.copy()
    orig_dm_stribeck = ctrl_mod.DM_STRIBECK_BOOST.copy()

    def _legacy_midpath(motion, acceleration):
        return acceleration if isinstance(motion, ctrl_mod.ContinuousTrajectoryMotion) else None

    def _restore():
        ctrl_mod._midpath_friction_accel = orig_midpath_fn
        ctrl_mod.DEFAULT_LINEAR_SHAPER = orig_shaper
        ctrl_mod.DEFAULT_LINEAR_PARAM = orig_lin_param
        ctrl_mod.DM_KI[:] = orig_dm_ki
        ctrl_mod.DM_KI_STATIC[:] = orig_dm_ki_static
        ctrl_mod.DM_STRIBECK_BOOST[:] = orig_dm_stribeck
        rst_mod.RIPPLE_HF_CUTOFF_HZ = orig_cutoff
        rst_mod.FRICTION_SMOOTH_SPEED = orig_fric_smooth
        policy.set_mit_gains(orig_kp, orig_kd)
        policy.set_friction_scale(orig_fscale)
        policy.set_ripple_scale(orig_rscale)
        policy.set_ripple_lead_s(orig_rlead)

    def _run_lin_round(active_step):
        active_step[0] = "STATIC_START"
        sleep(0.6)
        for step_lbl, y_goal in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
            active_step[0] = step_lbl
            diag = {}
            if not policy.move_linear_pose(0.3, y_goal, 0.3, 0.0, 0.0, 0.0, tolerance=0.001, timeout=30.0, diagnostics=diag):
                raise RuntimeError(f"{step_lbl} 未完成")
            print(f"  {step_lbl} · {diag.get('elapsed_s', 0):.2f}s · pos_err={diag.get('position_error_mm', 0):.2f}mm", flush=True)
            active_step[0] = "STATIC_MID" if step_lbl == "LIN_FWD" else "STATIC_END"
            sleep(0.5)

    def _session():
        try:
            with policy:
                print("\n移动到起点 (0.3, 0.3, 0.3, 0, 0, 0)...", flush=True)
                if not policy.move_to_pose(0.3, 0.3, 0.3, 0.0, 0.0, 0.0, tolerance=0.001, timeout=25.0):
                    raise RuntimeError("未能到达起点 (0.3, 0.3, 0.3)")

                for g in groups:
                    _restore()
                    sleep(0.15)
                    print(f"\n=== 执行 A/B 组 / Running {g} ===", flush=True)
                    if g == "L0_before":
                        ctrl_mod._midpath_friction_accel = _legacy_midpath
                        rst_mod.RIPPLE_HF_CUTOFF_HZ = 16.0
                    elif g == "L1_midpath_hf26":
                        rst_mod.RIPPLE_HF_CUTOFF_HZ = 26.0
                    elif g == "L2_plus_rscale":
                        rst_mod.RIPPLE_HF_CUTOFF_HZ = 26.0
                        r_new = [[0.75, 0.60], 0.70, 0.75, [1.00, 0.65], [1.00, 0.30], [0.60, 0.95]]
                        policy.set_ripple_scale(r_new)
                    elif g == "L3_plus_j5_stiff":
                        rst_mod.RIPPLE_HF_CUTOFF_HZ = 26.0
                        r_new = [[0.75, 0.60], 0.70, 0.75, [1.00, 0.65], [1.00, 0.30], [0.60, 0.95]]
                        policy.set_ripple_scale(r_new)
                        kp_n, kd_n = list(orig_kp), list(orig_kd)
                        kp_n[4] = 120.0; kd_n[4] = 5.3
                        policy.set_mit_gains(kp_n, kd_n)
                    elif g == "S0_current":
                        pass
                    elif g == "S1_soft_kp_kd":
                        policy.set_mit_gains([130.0, 150.0, 150.0, 95.0, 85.0, 75.0], [10.0, 14.0, 14.0, 4.5, 4.0, 3.0])
                    elif g == "S2_mid_kp_kd":
                        policy.set_mit_gains([165.0, 175.0, 175.0, 110.0, 95.0, 85.0], [13.0, 16.0, 16.0, 4.8, 4.2, 3.5])
                    elif g == "S3_speed_25":
                        def _run_lin_25(active_step):
                            active_step[0] = "STATIC_START"
                            sleep(0.5)
                            for step_lbl, y_goal in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
                                active_step[0] = step_lbl
                                diag = {}
                                if not policy.move_linear_pose(
                                    0.3, y_goal, 0.3, 0.0, 0.0, 0.0,
                                    speed=radians(25.0), tolerance=0.001, timeout=40.0, diagnostics=diag,
                                ):
                                    raise RuntimeError(f"{step_lbl} 未完成")
                                print(f"  {step_lbl} (25°/s) · {diag.get('elapsed_s', 0):.2f}s · pos_err={diag.get('position_error_mm', 0):.2f}mm", flush=True)
                                active_step[0] = "STATIC_MID" if step_lbl == "LIN_FWD" else "STATIC_END"
                                sleep(0.5)
                        _record_with_imu(policy, imu, out_dir / f"{g}.csv", _run_lin_25)
                        continue
                    elif g == "P0_baseline":
                        pass
                    elif g == "P1_zvd_6hz":
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)
                    elif g == "P2_chord_40_zvd":
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_PARAM = "chord"
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)
                    elif g in ("P3_speed_22_zvd", "P4_chord_22_zvd"):
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_PARAM = "chord" if g == "P4_chord_22_zvd" else "uniform"
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)
                        def _run_lin_22(active_step):
                            active_step[0] = "STATIC_START"
                            sleep(0.5)
                            for step_lbl, y_goal in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
                                active_step[0] = step_lbl
                                diag = {}
                                if not policy.move_linear_pose(
                                    0.3, y_goal, 0.3, 0.0, 0.0, 0.0,
                                    speed=radians(22.0), tolerance=0.001, timeout=45.0, diagnostics=diag,
                                ):
                                    raise RuntimeError(f"{step_lbl} 未完成")
                                print(f"  {step_lbl} (22°/s) · {diag.get('elapsed_s', 0):.2f}s · pos_err={diag.get('position_error_mm', 0):.2f}mm", flush=True)
                                active_step[0] = "STATIC_MID" if step_lbl == "LIN_FWD" else "STATIC_END"
                                sleep(0.5)
                        _record_with_imu(policy, imu, out_dir / f"{g}.csv", _run_lin_22)
                        continue
                    elif g == "Z0_p2_base":
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_PARAM = "chord"
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)
                    elif g == "Z1_tight_fric":
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_PARAM = "chord"
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)
                        rst_mod.FRICTION_SMOOTH_SPEED = 0.015
                    elif g == "Z2_tight_plus_j2f80":
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_PARAM = "chord"
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(6.0 if cfg.arm == "dm" else 6.8, zeta=0.15)
                        rst_mod.FRICTION_SMOOTH_SPEED = 0.015
                        f_new = list(orig_fscale) if not isinstance(orig_fscale, (int, float)) else [float(orig_fscale)] * 6
                        f_new[1] = 0.80
                        policy.set_friction_scale(f_new)
                    elif g == "M0_baseline":
                        pass
                    elif g == "M1_zvd_4hz_chord40":
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_PARAM = "chord"
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(4.0, zeta=0.20)
                    elif g in ("M2_zvd_4hz_chord28", "M3_m2_plus_ki"):
                        from rebot_policyik_sdk.motion import make_zvd_shaper
                        ctrl_mod.DEFAULT_LINEAR_PARAM = "chord"
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = make_zvd_shaper(4.0, zeta=0.20)
                        if g == "M3_m2_plus_ki":
                            ctrl_mod.DM_KI[:] = [55.0, 75.0, 75.0, 18.0, 12.0, 8.0]
                        def _run_lin_28(active_step):
                            active_step[0] = "STATIC_START"
                            sleep(0.5)
                            for step_lbl, y_goal in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
                                active_step[0] = step_lbl
                                diag = {}
                                if not policy.move_linear_pose(
                                    0.3, y_goal, 0.3, 0.0, 0.0, 0.0,
                                    speed=radians(28.0), tolerance=0.001, timeout=45.0, diagnostics=diag,
                                ):
                                    raise RuntimeError(f"{step_lbl} 未完成")
                                print(f"  {step_lbl} (28°/s chord) · {diag.get('elapsed_s', 0):.2f}s · pos_err={diag.get('position_error_mm', 0):.2f}mm", flush=True)
                                active_step[0] = "STATIC_MID" if step_lbl == "LIN_FWD" else "STATIC_END"
                                sleep(0.5)
                        _record_with_imu(policy, imu, out_dir / f"{g}.csv", _run_lin_28)
                        continue
                    elif g == "DA0_baseline":
                        pass
                    elif g == "DA1_no_host_damp":
                        policy.set_mit_gains(orig_kp, [5.0, 5.0, 5.0, orig_kd[3], orig_kd[4], orig_kd[5]])
                    elif g == "DA2_no_friction":
                        policy.set_friction_scale(0.0)
                        ctrl_mod.DM_STRIBECK_BOOST[:] = 0.0
                    elif g == "DA3_no_integral":
                        ctrl_mod.DM_KI[:] = 0.0
                        ctrl_mod.DM_KI_STATIC[:] = 0.0
                        with policy._changed:
                            policy._dm_integral.fill(0.0)
                    elif g == "DA4_soft_kp":
                        policy.set_mit_gains([120.0, 145.0, 140.0, 45.0, 32.0, 40.0], [5.0, 5.0, 5.0, 3.0, 1.8, 1.8])
                    elif g == "DA5_no_ripple":
                        policy.set_ripple_scale(0.0)
                    elif g == "D0_before":
                        ctrl_mod._midpath_friction_accel = _legacy_midpath
                    elif g == "D1_midpath_fric":
                        pass  # Uses new _midpath_friction_accel
                    elif g == "D2_plus_j5_stiff":
                        kp_n, kd_n = list(orig_kp), list(orig_kd)
                        kp_n[4] = 58.0; kd_n[4] = 2.8
                        policy.set_mit_gains(kp_n, kd_n)
                    elif g == "D3_plus_j4_j5":
                        kp_n, kd_n = list(orig_kp), list(orig_kd)
                        kp_n[3] = 70.0; kd_n[3] = 4.5
                        kp_n[4] = 58.0; kd_n[4] = 2.8
                        policy.set_mit_gains(kp_n, kd_n)
                    else:
                        print(f"未知组别 / Unknown group: {g}")
                        continue
                    _record_with_imu(policy, imu, out_dir / f"{g}.csv", _run_lin_round)

                # Optional RS cross-scenario non-regression check on Example 11 X×2 + PITCH×2
                if cfg.arm == "rs" and with_sweep and "L0_before" in groups and "L3_plus_j5_stiff" in groups:
                    spec = importlib.util.spec_from_file_location("ex11", REPO_ROOT / "examples/11_tcp_6axis_sweep.py")
                    ex11 = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(ex11)
                    _restore()
                    print("\n移动到中心点 (0.3, 0.0, 0.4) 做 X×2 / PITCH×2 跨场景防退化复核...", flush=True)
                    if not policy.move_to_pose(0.3, 0.0, 0.4, 0.0, 0.0, 0.0, tolerance=0.002, timeout=20.0):
                        raise RuntimeError("未能到达中心点 (0.3, 0.0, 0.4)")
                    q_center = policy._policy.reference.copy()
                    xyz_c, rot_c, _ = policy._policy.fk(q_center)
                    rpy_c = tuple(float(v) for v in pin.rpy.matrixToRpy(rot_c))
                    trajs = ex11._build_axis_trajectories(
                        policy._policy, policy._geometry, q_center, xyz_c, rpy_c,
                        0.10, (radians(50.0), radians(35.0), radians(40.0)), ("x", "pitch"), repeats=2,
                    )

                    def _run_xp(active_step):
                        active_step[0] = "STATIC"
                        sleep(0.5)
                        for lbl, knots in trajs:
                            active_step[0] = lbl
                            if not policy.follow_joint_trajectory(knots, speed=radians(45.0), timeout=30.0):
                                raise RuntimeError(f"{lbl} 未完成")
                            active_step[0] = "SETTLE"
                            sleep(0.3)

                    for tag in ("SWEEP_before", "SWEEP_L3"):
                        _restore()
                        sleep(0.15)
                        print(f"\n=== 执行跨场景复核 / Running {tag} ===", flush=True)
                        if tag == "SWEEP_before":
                            ctrl_mod._midpath_friction_accel = _legacy_midpath
                            rst_mod.RIPPLE_HF_CUTOFF_HZ = 16.0
                        else:
                            rst_mod.RIPPLE_HF_CUTOFF_HZ = 26.0
                            r_new = [[0.75, 0.60], 0.70, 0.75, [1.00, 0.65], [1.00, 0.30], [0.60, 0.95]]
                            policy.set_ripple_scale(r_new)
                            kp_n, kd_n = list(orig_kp), list(orig_kd)
                            kp_n[4] = 120.0; kd_n[4] = 5.3
                            policy.set_mit_gains(kp_n, kd_n)
                        _record_with_imu(policy, imu, out_dir / f"{tag}.csv", _run_xp)
                _restore()
        finally:
            _restore()
            imu.stop()

    run_console_session(policy, _session)


# =============================================================================
# Signal Processing & Graphical Report Generation
# =============================================================================

def _bandpass(sig: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, sig, axis=0)


def _band_rms_3d(sig: np.ndarray, fs: float, f1: float, f2: float) -> float:
    n = len(sig)
    win = np.hanning(n)
    wn = np.sqrt(np.mean(win ** 2))
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    m = (freqs >= f1) & (freqs < f2)
    if not np.any(m):
        return 0.0
    tot = 0.0
    for c in range(sig.shape[1]):
        s = sig[:, c] - np.mean(sig[:, c])
        sp = np.abs(np.fft.rfft(s * win)) / (n * wn) * np.sqrt(2.0)
        tot += float(np.sum(sp[m] ** 2))
    return float(np.sqrt(tot))


def load_capture(csv_path: Path, config_name: str, fs: float = 200.0) -> dict:
    import pinocchio as pin
    from rebot_policyik_sdk.actuator import RebotArm

    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    arm = RebotArm(config_name)
    pol = arm.policy._policy
    t_raw = np.array([float(r["t_s"]) for r in rows])
    t_raw -= t_raw[0]
    steps_raw = [r["step"] for r in rows]
    tu = np.arange(0.0, t_raw[-1], 1.0 / fs)

    def interp_cols(cols):
        return np.column_stack([np.interp(tu, t_raw, [float(r[c]) for r in rows]) for c in cols])

    acc = interp_cols(["ax", "ay", "az"])
    gyr = interp_cols(["gx", "gy", "gz"])
    q_ref = interp_cols([f"q_ref_{i}" for i in range(1, 7)])
    q_meas = interp_cols([f"q_meas_{i}" for i in range(1, 7)])
    tau = interp_cols([f"tau_{i}" for i in range(1, 7)])
    idx_raw = np.clip(np.searchsorted(t_raw, tu, side="right") - 1, 0, len(steps_raw) - 1)
    steps = np.array([steps_raw[i] for i in idx_raw])

    xyz_m = np.array([pol.fk(q)[0] for q in q_meas])
    dq_clean = np.gradient(q_meas, 1.0 / fs, axis=0)
    model, data = pol.model, pol.data
    fid = model.getFrameId(pol.frame)
    omega_enc = np.zeros((len(tu), 3))
    v_enc = np.zeros((len(tu), 3))
    for k in range(len(tu)):
        qf = pin.neutral(model); qf[:6] = q_meas[k]
        pin.computeJointJacobians(model, data, qf)
        pin.updateFramePlacement(model, data, fid)
        J = pin.getFrameJacobian(model, data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        tw = J[:, :6] @ dq_clean[k]
        v_enc[k] = tw[:3]
        omega_enc[k] = np.rad2deg(tw[3:])

    harm_orders = []
    rip = pol.tracking.urdf_ripple if pol.tracking is not None else pol.urdf_ripple
    if rip is not None:
        harm_orders = [h_ord for h_ord, _, _ in rip.harmonics]

    return dict(
        name=csv_path.stem, fs=fs, t=tu, steps=steps, acc=acc, gyr=gyr,
        q_ref=q_ref, q_meas=q_meas, dq_clean=dq_clean, tau=tau,
        xyz_m=xyz_m, v_enc=v_enc, omega_enc=omega_enc, harm_orders=harm_orders,
        arm=arm.policy.hardware_config.arm,
    )


def summarize_capture(cap: dict) -> dict:
    fs = cap["fs"]
    out = {}
    for lbl in ("STATIC_START", "LIN_FWD", "LIN_BACK", "X×2", "PITCH×2", "STATIC"):
        m = cap["steps"] == lbl
        if np.sum(m) < 40:
            continue
        acc, gyr, qm = cap["acc"][m], cap["gyr"][m], cap["q_meas"][m]
        xyz = cap["xyz_m"][m]
        if lbl == "X×2":
            idx = np.flatnonzero(xyz[:, 0] > 0.34)
            if len(idx) >= 80:
                splits = np.where(np.diff(idx) > 1)[0] + 1
                seg = max(np.split(idx, splits), key=len)
                acc, gyr, xyz = acc[seg], gyr[seg], xyz[seg]
        a1 = _band_rms_3d(acc, fs, 1.5, 5.5)
        a2 = _band_rms_3d(acc, fs, 5.5, 15.0)
        a3 = _band_rms_3d(acc, fs, 15.0, 45.0)
        g1 = _band_rms_3d(gyr, fs, 1.5, 5.5)
        g2 = _band_rms_3d(gyr, fs, 5.5, 15.0)
        z_ptp = float((np.max(xyz[:, 2]) - np.min(xyz[:, 2])) * 1000.0)
        err_max = np.rad2deg(np.max(np.abs(cap["q_ref"][m] - cap["q_meas"][m]), axis=0))
        out[lbl] = dict(a1=a1, a2=a2, a3=a3, g1=g1, g2=g2, z_ptp_mm=z_ptp, err_max_deg=err_max)
    return out


def analyze_ab_directory(data_dir: Path, config_name: str) -> int:
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        print(f"目录中没有 CSV 文件: {data_dir}")
        return 1
    print(f"\n================ IMU A/B 对比汇总 ({data_dir}) ================\n")
    all_sum = {}
    for p in csv_files:
        cap = load_capture(p, config_name)
        s = summarize_capture(cap)
        all_sum[p.stem] = s
        print(f"--- {p.stem} ---")
        for lbl, d in s.items():
            e_j5 = d["err_max_deg"][4]
            print(
                f"  {lbl:<12} | acc[1.5-5.5]={d['a1']:.3f} [5.5-15]={d['a2']:.3f} [15-45]={d['a3']:.3f} m/s² | "
                f"gyr[1.5-5.5]={d['g1']:.2f} [5.5-15]={d['g2']:.2f} °/s | Z_ptp={d['z_ptp_mm']:.2f}mm | J5_err={e_j5:.2f}°"
            )
    for base_key, target_step in (("L0_before", "LIN_FWD"), ("L0_before", "LIN_BACK"),
                                  ("S0_current", "LIN_FWD"), ("S0_current", "LIN_BACK"),
                                  ("P0_baseline", "LIN_FWD"), ("P0_baseline", "LIN_BACK"),
                                  ("Z0_p2_base", "LIN_FWD"), ("Z0_p2_base", "LIN_BACK"),
                                  ("M0_baseline", "LIN_FWD"), ("M0_baseline", "LIN_BACK"),
                                  ("DA0_baseline", "LIN_FWD"), ("DA0_baseline", "LIN_BACK"),
                                  ("I0_off", "LIN_FWD"), ("I0_off", "LIN_BACK"),
                                  ("D0_before", "LIN_FWD"), ("D0_before", "LIN_BACK"),
                                  ("SWEEP_before", "X×2"), ("SWEEP_before", "PITCH×2")):
        if base_key not in all_sum or target_step not in all_sum[base_key]:
            continue
        b = all_sum[base_key][target_step]
        prefix = base_key.split("_")[0][0]
        print(f"\n=== 相对 {base_key} 变化（{target_step}）===")
        for name, s in sorted(all_sum.items()):
            if target_step not in s:
                continue
            if base_key.startswith("SWEEP") and not name.startswith("SWEEP"):
                continue
            if not base_key.startswith("SWEEP") and name.startswith("SWEEP"):
                continue
            d = s[target_step]
            print(
                f"  {name:<18}: 1.5-5.5Hz acc={d['a1']:.3f} ({(d['a1']/b['a1']-1)*100:+5.1f}%) "
                f"gyr={d['g1']:.2f} ({(d['g1']/b['g1']-1)*100:+5.1f}%) | "
                f"5.5-15Hz acc={d['a2']:.3f} ({(d['a2']/b['a2']-1)*100:+5.1f}%) "
                f"gyr={d['g2']:.2f} ({(d['g2']/b['g2']-1)*100:+5.1f}%) | Z_ptp={d['z_ptp_mm']:.2f}mm"
            )
    return 0


def run_posvel_vs_mit(config_name: str, imu_port: str, baud: int, arm_channel: str | None, out_dir: Path) -> int:
    """Benchmark DM MIT (all feedforwards) vs motor-internal POS_VEL on identical LIN_FWD/LIN_BACK/EX11_X paths."""
    import pinocchio as pin
    from motorbridge import Controller, Mode, RID_KI_APR, RID_KI_ASR, RID_KP_APR, RID_KP_ASR
    from rebot_policyik_sdk.actuator import RebotArm
    from rebot_policyik_sdk.cli import quiet_planner
    from rebot_policyik_sdk.console import print_device, run_console_session
    from rebot_policyik_sdk.hardware_config import load_config

    quiet_planner()
    cfg_peek = load_config(config_name)
    if cfg_peek.arm != "dm":
        raise RuntimeError("--run-posvel-vs-mit 仅支持 DM 机型 (rebotarm_dm.yaml)")

    spec11 = importlib.util.spec_from_file_location("ex11", REPO_ROOT / "examples/11_tcp_6axis_sweep.py")
    ex11 = importlib.util.module_from_spec(spec11); spec11.loader.exec_module(ex11)

    exclude = {arm_channel} if arm_channel else set()
    imu = H30MiniReader(port=imu_port, baud=baud, exclude_ports=exclude)
    imu.start()
    print(f"IMU 已连接 / Connected ({imu.protocol}): {imu.port} @ {imu.active_baud} bps", flush=True)
    resolved_ch = resolve_dm_arm_channel(imu.port, cfg_peek.channel, override=arm_channel)
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_stats = {}

    def _extract_knots(csv_path: Path, step_name: str, n_knots: int = 35) -> list[np.ndarray]:
        cap = load_capture(csv_path, config_name)
        m = cap["steps"] == step_name
        qr = cap["q_ref"][m]
        if len(qr) < 2:
            return []
        idx = np.unique(np.linspace(0, len(qr) - 1, min(n_knots, len(qr)), dtype=int))
        return [qr[i].copy() for i in idx]

    def _run_one(tag: str, use_pos_vel: bool, ref_csv: Path | None = None) -> Path:
        arm = RebotArm(config_name, max_joint_speed=radians(40.0), max_fine_speed=radians(5.0), max_home_speed=radians(45.0))
        policy = arm.policy
        policy._bus.channel = resolved_ch
        print(f"\n================ [{tag}] 模式: {'POS_VEL (电机内部三环 vlim=32)' if use_pos_vel else 'MIT (主机 200Hz + 全前馈)'} ================", flush=True)
        print_device(policy)

        send_stamps: list[float] = []
        orig_send = policy._bus.send

        if use_pos_vel:
            def _cfg_pos_vel():
                for m in policy._bus.motors:
                    m.ensure_mode(Mode.POS_VEL, 1000)

            def _send_pos_vel(reference, gravity, stamp, *, guide_blend=0., velocity=None):
                send_stamps.append(monotonic())
                for m, j, p in zip(policy._bus.enabled, policy._bus.joints, reference):
                    policy._bus.require_fresh(stamp, f"Before POS_VEL output to {j.name}")
                    m.send_pos_vel(float(p), 32.0)

            policy._bus.configure_mode = _cfg_pos_vel
            policy._bus.send = _send_pos_vel
        else:
            def _timed_send(reference, gravity, stamp, *, guide_blend=0., velocity=None):
                send_stamps.append(monotonic())
                return orig_send(reference, gravity, stamp, guide_blend=guide_blend, velocity=velocity)

            policy._bus.send = _timed_send

        out_csv = out_dir / f"{tag}.csv"

        def _session():
            with policy:
                if use_pos_vel and ref_csv is not None:
                    knots_fwd = _extract_knots(ref_csv, "LIN_FWD", 35)
                    knots_back = _extract_knots(ref_csv, "LIN_BACK", 35)
                    knots_x = _extract_knots(ref_csv, "EX11_X", 45)
                    q_start = knots_fwd[0]
                    q_cur = policy._policy.reference.copy()
                    print("  [POS_VEL] 关节样条移动到起点 (跳过 PPO 精修区检查)...", flush=True)
                    if not policy.follow_joint_trajectory([q_cur, q_start], speed=radians(40.0), timeout=25.0):
                        raise RuntimeError(f"{tag}: 未能到达起点")

                    def _actions(active_step):
                        active_step[0] = "STATIC_START"
                        sleep(0.6)
                        print("  执行 LIN_FWD (同轨迹)...", flush=True)
                        active_step[0] = "LIN_FWD"
                        if not policy.follow_joint_trajectory(knots_fwd, speed=radians(40.0), timeout=30.0):
                            raise RuntimeError(f"{tag}: LIN_FWD 未完成")
                        active_step[0] = "SETTLE"
                        sleep(0.3)
                        print("  执行 LIN_BACK (同轨迹)...", flush=True)
                        active_step[0] = "LIN_BACK"
                        if not policy.follow_joint_trajectory(knots_back, speed=radians(40.0), timeout=30.0):
                            raise RuntimeError(f"{tag}: LIN_BACK 未完成")
                        active_step[0] = "SETTLE"
                        sleep(0.3)
                        if len(knots_x) >= 2:
                            print("  移动到 EX11 中心点并执行 EX11_X (同轨迹)...", flush=True)
                            active_step[0] = "TO_EX11"
                            if not policy.follow_joint_trajectory([policy._policy.reference.copy(), knots_x[0]], speed=radians(40.0), timeout=25.0):
                                raise RuntimeError(f"{tag}: 未能到达 EX11 中心点")
                            active_step[0] = "EX11_X"
                            if not policy.follow_joint_trajectory(knots_x, speed=radians(45.0), timeout=30.0):
                                raise RuntimeError(f"{tag}: EX11_X 未完成")
                        active_step[0] = "SETTLE_END"
                        sleep(0.3)

                    _record_with_imu(policy, imu, out_csv, _actions)
                else:
                    print("  移动到起点 (0.3, 0.3, 0.3, 0, 0, 0)...", flush=True)
                    if not policy.move_to_pose(0.3, 0.3, 0.3, 0.0, 0.0, 0.0, tolerance=0.002, timeout=25.0):
                        raise RuntimeError(f"{tag}: 未能到达起点")

                    def _actions(active_step):
                        active_step[0] = "STATIC_START"
                        sleep(0.6)
                        for step_lbl, yg in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
                            print(f"  执行 {step_lbl}...", flush=True)
                            active_step[0] = step_lbl
                            if not policy.move_linear_pose(0.3, yg, 0.3, 0.0, 0.0, 0.0, tolerance=0.002, timeout=30.0):
                                raise RuntimeError(f"{tag}: {step_lbl} 未完成")
                            active_step[0] = "SETTLE"
                            sleep(0.3)
                        print("  移动到示例 11 中心点 (0.3, 0.0, 0.4) 并执行 EX11_X...", flush=True)
                        active_step[0] = "TO_EX11"
                        if not policy.move_to_pose(0.3, 0.0, 0.4, 0.0, 0.0, 0.0, tolerance=0.002, timeout=25.0):
                            raise RuntimeError(f"{tag}: 未能到达 EX11 中心点")
                        q11 = policy._policy.reference.copy()
                        xyz11, rot11, _ = policy._policy.fk(q11)
                        rpy11 = tuple(float(v) for v in pin.rpy.matrixToRpy(rot11))
                        trajs = ex11._build_axis_trajectories(
                            policy._policy, policy._geometry, q11, tuple(float(v) for v in xyz11), rpy11,
                            0.10, (radians(50.0), radians(35.0), radians(40.0)), ("x",), repeats=2,
                        )
                        active_step[0] = "EX11_X"
                        if not policy.follow_joint_trajectory(trajs[0][1], speed=radians(45.0), timeout=30.0):
                            raise RuntimeError(f"{tag}: EX11_X 未完成")
                        active_step[0] = "SETTLE_END"
                        sleep(0.3)

                    _record_with_imu(policy, imu, out_csv, _actions)

        import rebot_policyik_sdk.motion as mot_mod
        orig_lead = mot_mod.REFERENCE_LEAD
        if use_pos_vel:
            mot_mod.REFERENCE_LEAD = 0.25
        try:
            run_console_session(policy, _session)
        finally:
            mot_mod.REFERENCE_LEAD = orig_lead
        if len(send_stamps) > 20:
            dts = np.diff(np.asarray(send_stamps)) * 1000.0
            timing_stats[tag] = (float(np.median(dts)), float(np.percentile(dts, 99)), float(np.max(dts)), int(np.sum(dts > 8.0)), len(dts))
        return out_csv

    try:
        csv_mit = out_dir / "M0_mit.csv"
        if csv_mit.exists():
            print(f"\n复用已有 {csv_mit.name}（跳过重复采集 MIT）", flush=True)
        else:
            csv_mit = _run_one("M0_mit", use_pos_vel=False)
            sleep(0.8)
        csv_pv = _run_one("M1_pos_vel", use_pos_vel=True, ref_csv=csv_mit)
    finally:
        imu.stop()
        # Restore MIT mode and read internal PID gains while safely disabled at home.
        try:
            bus = Controller.from_dm_serial(resolved_ch, 921600)
            print("\n================ DM 电机内部 POS_VEL 环路寄存器 (只读) ================")
            for j in cfg_peek.joints:
                m = bus.add_damiao_motor(j.motor_id, j.feedback_id, j.model)
                try:
                    kp_asr = m.damiao_get_param_f32(RID_KP_ASR, 300)
                    ki_asr = m.damiao_get_param_f32(RID_KI_ASR, 300)
                    kp_apr = m.damiao_get_param_f32(RID_KP_APR, 300)
                    ki_apr = m.damiao_get_param_f32(RID_KI_APR, 300)
                    print(f"  {j.name} ({j.model}): KP_ASR={kp_asr:.4f} KI_ASR={ki_asr:.4f} | KP_APR={kp_apr:.4f} KI_APR={ki_apr:.4f}")
                except Exception as exc:
                    print(f"  {j.name}: 寄存器读取跳过 ({exc})")
                try:
                    m.ensure_mode(Mode.MIT, 1000)
                except Exception:
                    pass
                m.close()
            bus.close()
        except Exception as exc:
            print(f"提示: 恢复 MIT 模式/读取寄存器跳过 ({exc})", file=sys.stderr)

    print("\n================ 主机 200 Hz 发包周期抖动统计 ================")
    for tag, (med, p99, mx, n8, tot) in timing_stats.items():
        print(f"  {tag:<12}: median={med:.2f}ms · p99={p99:.2f}ms · max={mx:.2f}ms · >8ms={n8}/{tot}")

    c_mit = load_capture(csv_mit, config_name)
    c_pv = load_capture(csv_pv, config_name)
    s_mit, s_pv = summarize_capture(c_mit), summarize_capture(c_pv)
    print("\n================ MIT vs POS_VEL 同轨迹 IMU 标杆对比 ================")
    for step in ("STATIC_START", "LIN_FWD", "LIN_BACK", "EX11_X"):
        if step not in s_mit or step not in s_pv:
            continue
        m0, m1 = s_mit[step], s_pv[step]
        g1_pct = (m1["g1"] / max(m0["g1"], 1e-9) - 1.0) * 100.0
        g2_pct = (m1["g2"] / max(m0["g2"], 1e-9) - 1.0) * 100.0
        a1_pct = (m1["a1"] / max(m0["a1"], 1e-9) - 1.0) * 100.0
        a2_pct = (m1["a2"] / max(m0["a2"], 1e-9) - 1.0) * 100.0
        print(f"\n[{step}]")
        print(f"  M0_mit    : acc[1.5-5.5]={m0['a1']:.3f} [5.5-15]={m0['a2']:.3f} [15-45]={m0['a3']:.3f} | gyr[1.5-5.5]={m0['g1']:.2f} [5.5-15]={m0['g2']:.2f}°/s | Z_ptp={m0['z_ptp_mm']:.2f}mm | J5_err={m0['err_max_deg'][4]:.2f}°")
        print(f"  M1_pos_vel: acc[1.5-5.5]={m1['a1']:.3f} ({a1_pct:+5.1f}%) [5.5-15]={m1['a2']:.3f} ({a2_pct:+5.1f}%) [15-45]={m1['a3']:.3f} | gyr[1.5-5.5]={m1['g1']:.2f} ({g1_pct:+5.1f}%) [5.5-15]={m1['g2']:.2f} ({g2_pct:+5.1f}%)°/s | Z_ptp={m1['z_ptp_mm']:.2f}mm | J5_err={m1['err_max_deg'][4]:.2f}°")
    generate_comparison_report([csv_mit, csv_pv], config_name, out_dir)
    return 0


def _fit_ringdown_mode(gyr_windows: list[np.ndarray], fs: float = 200.0) -> tuple[float, float, float]:
    """Estimate dominant 1st-mode frequency (Hz), damping ratio zeta, and SNR from free-ringdown gyro windows."""
    from scipy.signal import butter, hilbert, sosfiltfilt

    if not gyr_windows:
        return 3.5, 0.12, 0.0
    sos_wide = butter(4, [1.6, 8.0], btype="band", fs=fs, output="sos")
    nfft = 2048
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    psd_sum = np.zeros_like(freqs)
    filtered = []
    for w in gyr_windows:
        if len(w) < 60:
            continue
        wb = sosfiltfilt(sos_wide, w - np.mean(w, axis=0), axis=0)
        filtered.append(wb)
        win = np.hanning(len(wb))[:, None]
        spec = np.fft.rfft(wb * win, n=nfft, axis=0)
        psd_sum += np.sum(np.abs(spec) ** 2, axis=1)
    if not filtered:
        return 3.5, 0.12, 0.0

    band = (freqs >= 1.8) & (freqs <= 7.5)
    f_band = freqs[band]
    p_band = psd_sum[band]
    pk_i = int(np.argmax(p_band))
    fn = float(f_band[pk_i])
    snr = float(p_band[pk_i] / max(float(np.median(p_band)), 1e-12))

    # Narrowband Hilbert envelope decay fit for damping ratio zeta
    lo = max(1.2, fn * 0.72)
    hi = min(fs * 0.45, fn * 1.28)
    sos_nb = butter(3, [lo, hi], btype="band", fs=fs, output="sos")
    zetas = []
    for w in gyr_windows:
        if len(w) < 80:
            continue
        wn = sosfiltfilt(sos_nb, w - np.mean(w, axis=0), axis=0)
        env = np.sqrt(np.sum(np.abs(hilbert(wn, axis=0)) ** 2, axis=1))
        n_fit = min(len(env), int(0.8 * fs))
        e_sub = env[:n_fit]
        pk = int(np.argmax(e_sub[: max(10, int(0.2 * fs))]))
        e_dec = e_sub[pk:]
        if len(e_dec) < 25 or e_dec[0] <= 1e-6:
            continue
        mask = e_dec > 0.15 * e_dec[0]
        if np.sum(mask) < 20:
            continue
        t_dec = np.arange(len(e_dec), dtype=float)[mask] / fs
        y_log = np.log(np.maximum(e_dec[mask], 1e-9))
        slope = float(np.polyfit(t_dec, y_log, 1)[0])
        if slope < -0.1:
            z_est = -slope / (2.0 * np.pi * fn)
            if 0.04 <= z_est <= 0.35:
                zetas.append(z_est)
    zeta = float(np.median(zetas)) if zetas else 0.12
    zeta = float(np.clip(zeta, 0.06, 0.25))
    return fn, zeta, snr


def run_calibrate_modal(config_name: str, imu_port: str, baud: int, arm_channel: str | None, out_dir: Path) -> int:
    """~60-second offline H30MINI IMU pose-dependent modal calibration -> writes calibration_dir/modal_shaper.yaml."""
    import yaml
    import pinocchio as pin
    import rebot_policyik_sdk.controller as ctrl_mod
    import rebot_policyik_sdk.motion as mot_mod
    from rebot_policyik_sdk.console import print_device, run_console_session
    from rebot_policyik_sdk.hardware_config import load_config

    arm, policy, imu = _init_arm_and_imu(config_name, imu_port, baud, arm_channel)
    print_device(policy)
    cfg = policy.hardware_config
    modal_yaml = cfg.gravity_urdf.parent / "modal_shaper.yaml"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    poses = [
        ("R22", (0.22, 0.00, 0.42, 0.0, 0.0, 0.0)),
        ("R30", (0.30, 0.00, 0.35, 0.0, 0.0, 0.0)),
        ("R38", (0.38, 0.00, 0.30, 0.0, 0.0, 0.0)),
        ("R44", (0.31, 0.31, 0.30, 0.0, 0.0, 0.0)),
    ]

    def _session():
        orig_lsh = ctrl_mod.DEFAULT_LINEAR_SHAPER
        orig_tsh = ctrl_mod.DEFAULT_TRAJ_SHAPER
        orig_acc = mot_mod.MAX_JOINT_ACCEL
        try:
            ctrl_mod.DEFAULT_LINEAR_SHAPER = None
            ctrl_mod.DEFAULT_TRAJ_SHAPER = None
            with policy:
                pol = policy._policy
                model, data = pol.model, pol.data
                fid = model.getFrameId(pol.frame)
                for tag, pose in poses:
                    print(f"\n[{tag}] 移动到标定位姿 XYZ={pose[:3]}...", flush=True)
                    if not policy.move_to_pose(*pose, tolerance=0.005, timeout=25.0):
                        print(f"  跳过 {tag}: 未能到达位姿", flush=True)
                        continue
                    sleep(0.4)
                    q0 = policy._policy.reference.copy()
                    xyz0, _, _ = pol.fk(q0)
                    reach = float(np.hypot(xyz0[0], xyz0[1]))

                    qf = pin.neutral(model); qf[:6] = q0
                    pin.computeJointJacobians(model, data, qf)
                    pin.updateFramePlacement(model, data, fid)
                    Jpos = pin.getFrameJacobian(model, data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :6]
                    Jpinv = np.linalg.pinv(Jpos, rcond=1e-2)

                    windows = []
                    mot_mod.MAX_JOINT_ACCEL = 2.6  # Crisp 12 mm micro-tap to cleanly excite 2-6 Hz mode
                    try:
                        for d_lbl, d_xyz in (("Z", np.array([0.0, 0.0, 0.012])), ("Y", np.array([0.0, 0.012, 0.0]))):
                            dq = Jpinv @ d_xyz
                            mx = float(np.max(np.abs(dq)))
                            if mx > radians(4.0):
                                dq = dq * (radians(4.0) / mx)
                            q_tap = np.clip(q0 + dq, policy._geometry.command_low + 0.02, policy._geometry.command_high - 0.02)
                            for q_tgt in (q_tap, q0):
                                imu.pop_samples()
                                if not policy.follow_joint_trajectory([policy._policy.reference.copy(), q_tgt], speed=radians(55.0), timeout=8.0):
                                    continue
                                t_stop = monotonic()
                                sleep(1.35)
                                rows_imu = imu.pop_samples()
                                ring = np.array(
                                    [[item["gx"], item["gy"], item["gz"]]
                                     for ts, item in rows_imu
                                     if ts >= t_stop + 0.04 and np.isfinite(item.get("gx", float("nan")))],
                                    dtype=float,
                                )
                                if len(ring) >= 80:
                                    windows.append(ring)
                    finally:
                        mot_mod.MAX_JOINT_ACCEL = orig_acc

                    fn, zt, snr = _fit_ringdown_mode(windows, fs=200.0)
                    print(f"  {tag} (reach={reach:.3f}m): fn={fn:.2f} Hz · ζ={zt:.3f} · SNR={snr:.1f}x ({len(windows)} ringdowns)", flush=True)
                    results.append(dict(reach_m=round(reach, 3), freq_hz=round(fn, 2), zeta=round(zt, 3)))
        finally:
            ctrl_mod.DEFAULT_LINEAR_SHAPER = orig_lsh
            ctrl_mod.DEFAULT_TRAJ_SHAPER = orig_tsh
            mot_mod.MAX_JOINT_ACCEL = orig_acc
            imu.stop()

    run_console_session(policy, _session)
    if not results:
        print("标定失败：未获得有效模态数据", file=sys.stderr)
        return 1
    results.sort(key=lambda item: item["reach_m"])
    payload = {
        "shaper_type": "ei",
        "v_tol": 0.05,
        "min_ramp_s": 0.90,
        "points": results,
    }
    modal_yaml.write_text(
        "# 离线 H30MINI IMU 姿态模态标定表（运行时零 IMU 依赖）\n"
        + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    )
    loaded = load_config(config_name)
    print(f"\n已写入模态整形配置 / Saved modal shaper config: {modal_yaml}")
    print(f"校验加载成功 / Verified modal_shaper: {loaded.modal_shaper}")
    return 0


def run_dm_modal_ab(config_name: str, imu_port: str, baud: int, arm_channel: str | None, out_dir: Path) -> int:
    """Full-scenario IMU A/B (Ex10 lin Y + Ex11 X/Y + Ex12 CONE) across Baseline vs Modal EI @ 40/30/25 deg/s."""
    from dataclasses import replace
    import pinocchio as pin
    import rebot_policyik_sdk.controller as ctrl_mod
    from rebot_policyik_sdk.console import print_device, run_console_session

    spec11 = importlib.util.spec_from_file_location("ex11", REPO_ROOT / "examples/11_tcp_6axis_sweep.py")
    ex11 = importlib.util.module_from_spec(spec11); spec11.loader.exec_module(ex11)
    spec12 = importlib.util.spec_from_file_location("ex12", REPO_ROOT / "examples/12_tcp_point_orbit.py")
    ex12 = importlib.util.module_from_spec(spec12); spec12.loader.exec_module(ex12)

    arm, policy, imu = _init_arm_and_imu(config_name, imu_port, baud, arm_channel)
    print_device(policy)
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_modal = policy.hardware_config.modal_shaper
    if orig_modal is None:
        print("警告: 当前未检测到 modal_shaper.yaml，请先运行 --calibrate-modal！", file=sys.stderr)

    groups = [
        ("B0_baseline", False, 40.0),
        ("B1_modal_40", True, 40.0),
        ("B2_modal_30", True, 30.0),
        ("B3_modal_25", True, 25.0),
    ]

    def _session():
        orig_lsh = ctrl_mod.DEFAULT_LINEAR_SHAPER
        orig_tsh = ctrl_mod.DEFAULT_TRAJ_SHAPER
        orig_cfg = policy.hardware_config
        orig_speed = policy._speed
        try:
            with policy:
                for tag, use_modal, spd_deg in groups:
                    print(f"\n================ 执行 A/B 组: {tag} (modal={'ON' if use_modal else 'OFF'}, speed={spd_deg:g}°/s) ================", flush=True)
                    if use_modal:
                        policy.hardware_config = orig_cfg
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = "auto"
                        ctrl_mod.DEFAULT_TRAJ_SHAPER = "auto"
                    else:
                        policy.hardware_config = replace(orig_cfg, modal_shaper=None)
                        ctrl_mod.DEFAULT_LINEAR_SHAPER = "auto"  # old 6.0 Hz ZVD on lin only
                        ctrl_mod.DEFAULT_TRAJ_SHAPER = None      # old None on Ex11/Ex12
                    spd_rad = radians(spd_deg)
                    policy._speed = spd_rad

                    def _actions(active_step):
                        active_step[0] = "TO_LIN"
                        if not policy.move_to_pose(0.3, 0.3, 0.3, 0.0, 0.0, 0.0, tolerance=0.002, timeout=30.0):
                            raise RuntimeError(f"{tag}: 未能到达 lin 起点")
                        active_step[0] = "STATIC_START"
                        sleep(0.5)
                        for lbl, yg in (("LIN_FWD", -0.3), ("LIN_BACK", 0.3)):
                            active_step[0] = lbl
                            if not policy.move_linear_pose(0.3, yg, 0.3, 0.0, 0.0, 0.0, speed=spd_rad, tolerance=0.002, timeout=35.0):
                                raise RuntimeError(f"{tag}: {lbl} 未完成")
                            active_step[0] = "SETTLE"
                            sleep(0.3)

                        active_step[0] = "TO_EX11"
                        if not policy.move_to_pose(0.3, 0.0, 0.4, 0.0, 0.0, 0.0, tolerance=0.002, timeout=30.0):
                            raise RuntimeError(f"{tag}: 未能到达 EX11 中心点")
                        q11 = policy._policy.reference.copy()
                        xyz11, rot11, _ = policy._policy.fk(q11)
                        rpy11 = tuple(float(v) for v in pin.rpy.matrixToRpy(rot11))
                        trajs11 = ex11._build_axis_trajectories(
                            policy._policy, policy._geometry, q11, tuple(float(v) for v in xyz11), rpy11,
                            0.10, (radians(50.0), radians(35.0), radians(40.0)), ("x", "y"), repeats=1,
                        )
                        for ax_lbl, knots in trajs11:
                            active_step[0] = f"EX11_{ax_lbl.split('×')[0]}"
                            if not policy.follow_joint_trajectory(knots, speed=spd_rad, timeout=35.0):
                                raise RuntimeError(f"{tag}: {ax_lbl} 未完成")
                            active_step[0] = "SETTLE"
                            sleep(0.25)

                        active_step[0] = "TO_EX12"
                        if not policy.move_to_pose(0.3, 0.0, 0.3, 0.0, radians(25.0), 0.0, tolerance=0.002, timeout=30.0):
                            raise RuntimeError(f"{tag}: 未能到达 EX12 中心点")
                        q12 = policy._policy.reference.copy()
                        xyz12, rot12, _ = policy._policy.fk(q12)
                        rpy12 = tuple(float(v) for v in pin.rpy.matrixToRpy(rot12))
                        trajs12 = ex12._build_trajectories(
                            policy._policy, policy._geometry, q12, tuple(float(v) for v in xyz12), rpy12,
                            mode="pivot", tilt_rad=radians(25.0), roll_rad=radians(50.0),
                            radius=0.06, samples_per_loop=48, loops=1,
                        )
                        knots_cone = trajs12[0][1]
                        active_step[0] = "EX12_CONE"
                        if not policy.follow_joint_trajectory(knots_cone, speed=spd_rad, timeout=45.0):
                            raise RuntimeError(f"{tag}: EX12_CONE 未完成")
                        active_step[0] = "SETTLE_END"
                        sleep(0.3)

                    _record_with_imu(policy, imu, out_dir / f"{tag}.csv", _actions)
        finally:
            policy.hardware_config = orig_cfg
            policy._speed = orig_speed
            ctrl_mod.DEFAULT_LINEAR_SHAPER = orig_lsh
            ctrl_mod.DEFAULT_TRAJ_SHAPER = orig_tsh
            imu.stop()

    run_console_session(policy, _session)

    # Summarize all 3 scenarios (Ex10 LIN, Ex11 X/Y, Ex12 CONE) vs B0_baseline
    print(f"\n================ DM 模态整形 + 速度分档全场景验收 ({out_dir}) ================")
    caps = {tag: load_capture(out_dir / f"{tag}.csv", config_name) for tag, _, _ in groups if (out_dir / f"{tag}.csv").exists()}
    if "B0_baseline" not in caps:
        return 1

    def _step_g1(cap, lbls):
        vals = []
        for lbl in lbls:
            m = cap["steps"] == lbl
            if np.sum(m) >= 40:
                vals.append(_band_rms_3d(cap["gyr"][m], cap["fs"], 1.5, 5.5))
        return float(np.mean(vals)) if vals else float("nan")

    b0 = caps["B0_baseline"]
    b0_lin = _step_g1(b0, ("LIN_FWD", "LIN_BACK"))
    b0_x11 = _step_g1(b0, ("EX11_X", "EX11_Y"))
    b0_c12 = _step_g1(b0, ("EX12_CONE",))
    print(f"{'组名':<14} | {'Ex10 lin Y (°/s)':>22} | {'Ex11 X/Y (°/s)':>22} | {'Ex12 CONE (°/s)':>22} | 三场景均≥50%?")
    print("-" * 104)
    for tag, _, _ in groups:
        if tag not in caps:
            continue
        c = caps[tag]
        v_lin = _step_g1(c, ("LIN_FWD", "LIN_BACK"))
        v_x11 = _step_g1(c, ("EX11_X", "EX11_Y"))
        v_c12 = _step_g1(c, ("EX12_CONE",))
        p_lin = (v_lin / max(b0_lin, 1e-9) - 1.0) * 100.0
        p_x11 = (v_x11 / max(b0_x11, 1e-9) - 1.0) * 100.0
        p_c12 = (v_c12 / max(b0_c12, 1e-9) - 1.0) * 100.0
        ok = "PASS" if (p_lin <= -50.0 and p_x11 <= -50.0 and p_c12 <= -50.0) else "-"
        print(f"{tag:<14} | {v_lin:6.2f} ({p_lin:+6.1f}%) | {v_x11:6.2f} ({p_x11:+6.1f}%) | {v_c12:6.2f} ({p_c12:+6.1f}%) | {ok}")
    return 0


def generate_comparison_report(csv_paths: list[Path], config_name: str, out_dir: Path) -> list[Path]:
    """Generate publication-ready single-run or Before-vs-After graphical IMU comparison plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram, welch

    out_dir.mkdir(parents=True, exist_ok=True)
    caps = [load_capture(p, config_name) for p in csv_paths]
    saved = []

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.alpha": 0.55,
    })

    if len(caps) == 2:
        c0, c1 = caps[0], caps[1]
        fs = c0["fs"]
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
        fig.patch.set_facecolor("white")
        arm_tag = c0["arm"].upper()
        fig.suptitle(f"B601-{arm_tag} Linear Y Before vs After Optimization ({c0['name']} vs {c1['name']})",
                     fontsize=13, fontweight="bold")

        # 1. Gyro PSD overlay (LIN_FWD)
        ax = axes[0, 0]
        for cap, col, ls, lbl in ((c0, "#dc2626", "-", f"Before ({c0['name']})"), (c1, "#0f766e", "-", f"After ({c1['name']})")):
            m = cap["steps"] == "LIN_FWD"
            g_m = np.linalg.norm(cap["gyr"][m] - np.mean(cap["gyr"][m], axis=0), axis=1)
            f_w, p_w = welch(g_m, fs=fs, nperseg=min(512, len(g_m)))
            ax.semilogy(f_w, np.sqrt(p_w), color=col, ls=ls, lw=1.8, label=lbl)
        ax.axvspan(1.5, 5.5, color="#fef3c7", alpha=0.45)
        ax.axvspan(5.5, 15.0, color="#fee2e2", alpha=0.30)
        ax.set_xlim(0.5, 35.0)
        ax.set_xlabel("Frequency (Hz)", fontweight="bold")
        ax.set_ylabel("IMU Gyro ASD (°/s / √Hz)", fontweight="bold")
        ax.set_title("A. LIN_FWD Gyro Spectrum", fontweight="bold")
        ax.grid(True, which="both", ls="--", lw=0.5)
        ax.legend(fontsize=8.5)

        # 2. Spatial jitter profile along Y (1.5-5.5 Hz & 5.5-15 Hz)
        ax = axes[0, 1]
        bins = np.linspace(-0.30, 0.30, 13)
        bin_c = 0.5 * (bins[:-1] + bins[1:]) * 1000.0
        for cap, col, tag in ((c0, "#dc2626", "Before"), (c1, "#0f766e", "After")):
            m = (cap["steps"] == "LIN_FWD") & (np.linalg.norm(cap["v_enc"], axis=1) > 0.015)
            y_m = cap["xyz_m"][m, 1]
            glo = _bandpass(cap["gyr"], fs, 1.5, 5.5)[m]
            gmi = _bandpass(cap["gyr"], fs, 5.5, 15.0)[m]
            vlo, vmi = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                mb = (y_m >= b0) & (y_m < b1)
                vlo.append(float(np.sqrt(np.mean(np.sum(glo[mb] ** 2, axis=1)))) if np.sum(mb) >= 12 else np.nan)
                vmi.append(float(np.sqrt(np.mean(np.sum(gmi[mb] ** 2, axis=1)))) if np.sum(mb) >= 12 else np.nan)
            ax.plot(bin_c, vlo, color=col, marker="o", lw=1.8, ms=4.5, label=f"{tag} 1.5-5.5Hz")
            ax.plot(bin_c, vmi, color=col, marker="s", lw=1.2, ls="--", alpha=0.75, ms=3.5, label=f"{tag} 5.5-15Hz")
        ax.axvline(0.0, color="#f59e0b", ls="--", lw=1.2)
        ax.set_xlabel("TCP Y Position (mm)", fontweight="bold")
        ax.set_ylabel("IMU Gyro RMS (°/s)", fontweight="bold")
        ax.set_title("B. Spatial Jitter Profile Along Y", fontweight="bold")
        ax.grid(True, ls="--", lw=0.5)
        ax.legend(fontsize=8.0, ncol=2)

        # 3. Z Straightness deviation vs Y
        ax = axes[1, 0]
        for cap, col, tag in ((c0, "#dc2626", "Before"), (c1, "#0f766e", "After")):
            m = cap["steps"] == "LIN_FWD"
            ax.plot(cap["xyz_m"][m, 1] * 1000.0, (cap["xyz_m"][m, 2] - 0.3) * 1000.0, color=col, lw=1.5, label=f"{tag} Z dev")
        ax.axvline(0.0, color="#f59e0b", ls="--", lw=1.2)
        ax.set_xlabel("TCP Y Position (mm)", fontweight="bold")
        ax.set_ylabel("Measured Z Deviation (mm)", fontweight="bold")
        ax.set_title("C. Vertical Z Straightness Deviation", fontweight="bold")
        ax.grid(True, ls="--", lw=0.5)
        ax.legend(fontsize=8.5)

        # 4. Band RMS summary bar chart (LIN_FWD + LIN_BACK mean)
        ax = axes[1, 1]
        s0, s1 = summarize_capture(c0), summarize_capture(c1)
        keys = [k for k in ("LIN_FWD", "LIN_BACK") if k in s0 and k in s1]
        metrics = [
            ("Acc 1.5-5.5\n(m/s²)", np.mean([s0[k]["a1"] for k in keys]), np.mean([s1[k]["a1"] for k in keys])),
            ("Acc 5.5-15\n(m/s²)", np.mean([s0[k]["a2"] for k in keys]), np.mean([s1[k]["a2"] for k in keys])),
            ("Gyr 1.5-5.5\n(°/s)", np.mean([s0[k]["g1"] for k in keys]), np.mean([s1[k]["g1"] for k in keys])),
            ("Gyr 5.5-15\n(°/s)", np.mean([s0[k]["g2"] for k in keys]), np.mean([s1[k]["g2"] for k in keys])),
            ("J5 Max Err\n(°)", np.mean([s0[k]["err_max_deg"][4] for k in keys]), np.mean([s1[k]["err_max_deg"][4] for k in keys])),
        ]
        x = np.arange(len(metrics))
        w = 0.35
        b0 = [m[1] for m in metrics]; b1 = [m[2] for m in metrics]
        ax.bar(x - w / 2, b0, width=w, color="#dc2626", alpha=0.85, label="Before")
        ax.bar(x + w / 2, b1, width=w, color="#0f766e", alpha=0.90, label="After")
        for i, (v0, v1) in enumerate(zip(b0, b1)):
            pct = (v1 / max(v0, 1e-9) - 1.0) * 100.0
            ax.text(i + w / 2, v1 + 0.03 * max(b0 + b1), f"{pct:+.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
        ax.set_title("D. Mean LIN_FWD/LIN_BACK Metrics", fontweight="bold")
        ax.grid(True, axis="y", ls="--", lw=0.5)
        ax.legend(fontsize=8.5)

        plt.tight_layout()
        out_png = out_dir / f"{c0['arm']}_before_after_compare.png"
        fig.savefig(out_png, dpi=160)
        plt.close(fig)
        saved.append(out_png)
        print(f"Saved comparison figure: {out_png}")
        return saved

    # Single-capture spectrogram + time-domain report
    cap = caps[0]
    fs = cap["fs"]
    m = cap["steps"] == "LIN_FWD"
    if not np.any(m):
        m = np.ones(len(cap["t"]), dtype=bool)
    t_f = cap["t"][m] - cap["t"][m][0]
    gyr_bp = _bandpass(cap["gyr"][m], fs, 1.5, 15.0)
    xyz_f = cap["xyz_m"][m]
    dq_f = np.rad2deg(cap["dq_clean"][m])
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True)
    fig.patch.set_facecolor("white")
    axes[0].plot(t_f, (xyz_f[:, 0] - 0.3) * 1000.0, label="X dev (mm)")
    axes[0].plot(t_f, (xyz_f[:, 2] - 0.3) * 1000.0, label="Z dev (mm)")
    axes[0].set_ylabel("TCP Dev (mm)", fontweight="bold")
    axes[0].set_title(f"B601-{cap['arm'].upper()} Linear Y IMU Overview ({cap['name']})", fontweight="bold")
    axes[0].grid(True, ls="--", lw=0.5); axes[0].legend()

    axes[1].plot(t_f, gyr_bp[:, 0], lw=1.0, label="gx (1.5-15Hz)")
    axes[1].plot(t_f, gyr_bp[:, 1], lw=1.0, label="gy (1.5-15Hz)")
    axes[1].plot(t_f, gyr_bp[:, 2], lw=1.0, label="gz (1.5-15Hz)")
    axes[1].set_ylabel("IMU Gyro (°/s)", fontweight="bold")
    axes[1].grid(True, ls="--", lw=0.5); axes[1].legend(ncol=3)

    g_tot = np.linalg.norm(cap["gyr"][m] - np.mean(cap["gyr"][m], axis=0), axis=1)
    f_sp, t_sp, Sxx = spectrogram(g_tot, fs=fs, nperseg=128, noverlap=116, window="hann")
    pcm = axes[2].pcolormesh(t_sp, f_sp, 10.0 * np.log10(np.maximum(Sxx, 1e-8)), shading="gouraud", cmap="magma", vmin=-35, vmax=5)
    axes[2].set_ylim(0.5, 35.0)
    axes[2].set_ylabel("Freq (Hz)", fontweight="bold")
    axes[2].set_xlabel("Time (s)", fontweight="bold")
    fig.colorbar(pcm, ax=axes[2], pad=0.01)
    plt.tight_layout()
    out_png = out_dir / f"{cap['name']}_overview.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    saved.append(out_png)
    print(f"Saved overview figure: {out_png}")
    return saved


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="H30MINI 末端 IMU 振动诊断、双机型 A/B 验证与图形化报告工具")
    p.add_argument("--config", default="rebotarm_rs.yaml", help="机械臂配置 YAML (rebotarm_rs.yaml 或 rebotarm_dm.yaml)")
    p.add_argument("--imu-port", default="auto", help="H30MINI 串口设备（默认 auto 自动只读识别）")
    p.add_argument("--baud", type=int, default=0, help="IMU 波特率（0 自动探测 460800/921600/230400/115200）")
    p.add_argument("--arm-channel", default=None, help="覆盖 DM 机械臂串口（双 USB 串口时自动避让，也可手动指定）")
    p.add_argument("--check-imu", action="store_true", help="仅做 2 秒静止 IMU 连通性与噪底校验（不动机械臂）")
    p.add_argument("--run-lin-y", action="store_true", help="采集示例 10 (0.3,0.3,0.3) <-> lin (0.3,-0.3,0.3) 同步数据并出图")
    p.add_argument("--run-full-audit", action="store_true", help="一次采集 lin Y + 示例 11 六轴 + 示例 12 CONE 同步 IMU 数据并输出标定健康度体检")
    p.add_argument("--run-ex11-x-ab", action="store_true", help="针对 EX11_X 过零重力撞齿隙执行 45 秒加速度与 ZVD 对比")
    p.add_argument("--run-posvel-vs-mit", action="store_true", help="DM 专用：同轨迹对比 MIT (全前馈) vs POS_VEL (电机内部三环) 并读取发包抖动与内部 PID 寄存器")
    p.add_argument("--calibrate-modal", action="store_true", help="约 1 分钟离线 H30MINI IMU 姿态模态标定，生成 calibration_dir/modal_shaper.yaml")
    p.add_argument("--run-dm-modal-ab", action="store_true", help="DM 全场景（Ex10+Ex11+Ex12）模态 EI 整形与 40/30/25°/s 速度分档 IMU A/B 验收")
    p.add_argument("--run-lin-ab", action="store_true", help="在真机上执行 lin Y 零滞后 A/B 对比（RS 默认附带 X×2/PITCH×2 复核）")
    p.add_argument("--no-sweep", action="store_true", help="RS --run-lin-ab 时跳过 X×2/PITCH×2 跨场景复核")
    p.add_argument("--groups", nargs="+", default=None, help="自定义要运行的 A/B 组名")
    p.add_argument("--analyze-dir", type=Path, default=None, help="汇总分析目录内全部 A/B CSV")
    p.add_argument("--report", nargs="+", type=Path, default=None, help="输入 1 个 CSV 输出概览图，或 2 个 CSV 输出前后对比图")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/rebot_imu_diag"), help="CSV 与图形报告输出目录")
    args = p.parse_args(argv)

    if args.check_imu:
        return check_imu(args.imu_port, args.baud)
    if args.analyze_dir is not None:
        return analyze_ab_directory(args.analyze_dir, args.config)
    if args.report is not None:
        generate_comparison_report(args.report, args.config, args.out_dir)
        return 0
    if args.run_ex11_x_ab:
        run_ex11_x_ab(args.config, args.imu_port, args.baud, args.arm_channel, args.out_dir)
        return 0
    if args.run_posvel_vs_mit:
        return run_posvel_vs_mit(args.config, args.imu_port, args.baud, args.arm_channel, args.out_dir)
    if args.calibrate_modal:
        return run_calibrate_modal(args.config, args.imu_port, args.baud, args.arm_channel, args.out_dir)
    if args.run_dm_modal_ab:
        return run_dm_modal_ab(args.config, args.imu_port, args.baud, args.arm_channel, args.out_dir)
    if args.run_full_audit:
        csv_path = run_full_audit(args.config, args.imu_port, args.baud, args.arm_channel, args.out_dir)
        return analyze_full_audit(csv_path, args.config)
    if args.run_lin_y:
        csv_path = run_lin_y_capture(args.config, args.imu_port, args.baud, args.arm_channel, args.out_dir)
        analyze_ab_directory(args.out_dir, args.config)
        generate_comparison_report([csv_path], args.config, args.out_dir)
        return 0
    if args.run_lin_ab:
        run_lin_ab_session(
            args.config, args.imu_port, args.baud, args.arm_channel,
            args.out_dir, groups=args.groups, with_sweep=not args.no_sweep,
        )
        return analyze_ab_directory(args.out_dir, args.config)
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
