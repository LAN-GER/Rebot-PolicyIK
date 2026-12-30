"""编码器只读预检 / Evaluate a PolicyIK proposal from real B601 encoders without issuing motor setpoints."""

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np
import torch

from rebot_policyik_sdk.cli import CommandParser, run_cli, short_reason
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, config_path, load_config
from rebot_policyik_sdk.servo_io import DEFAULT_J2_ZERO_DEG, DEFAULT_J3_ZERO_DEG, add_zero_tolerance_arguments
from . import __version__
from .env import CONTROL_DT, HORIZON, _model, bundled_checkpoint
from .verify_rs_mit import export_actor, trajectory_checks

ROOT = Path(__file__).resolve().parents[1]
READER_PYTHON = ROOT / ".venv-hardware/bin/python"
OFFSET = np.array([0., 0., .005])  # requested first trial, in base-frame metres


def read_shadow(config, reader):
    model = _model(load_config(config).arm)
    data = mujoco.MjData(model)
    indices = [model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
    samples = []
    cmd = [str(reader), str(Path(__file__).with_name("rs_readback.py")), "--config", str(config.resolve()), "--samples", str(HORIZON)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as process:
        try:
            for line in process.stdout:
                r = json.loads(line)
                q = np.array(r["q_rad"], dtype=float)
                if q.shape != (6,) or not np.isfinite(q).all():
                    raise ValueError("Invalid encoder positions")
                if samples and r["t"] <= samples[-1]["t"]:
                    raise ValueError("Non-monotonic feedback timestamps")
                data.qpos[indices] = q
                mujoco.mj_kinematics(model, data)
                samples.append(dict(**r, tcp_fk_m=data.site("tcp").xpos.tolist()))
        finally:
            if len(samples) != HORIZON:
                process.terminate()
        if process.wait() or len(samples) != HORIZON:
            raise RuntimeError("Incomplete hardware readback")
    return samples


def evaluate_capture(live, config, reader, actor, *, j2_zero_tolerance_deg=DEFAULT_J2_ZERO_DEG,
                     j3_zero_tolerance_deg=DEFAULT_J3_ZERO_DEG):
    # Use a separate SDK process with in-memory motors, never the live CAN reader.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "encoders.json"
        path.write_text(json.dumps(dict(live_shadow=live, j2_zero_tolerance_deg=j2_zero_tolerance_deg,
                                        j3_zero_tolerance_deg=j3_zero_tolerance_deg), allow_nan=False))
        output = Path(tmp) / "replay.json"
        subprocess.run([str(reader), str(Path(__file__).with_name("sdk_shadow_plant.py")),
                        str(path), str(actor.resolve()), str(output), str(config.resolve())], check=True)
        setup, trace, fault = json.loads(output.read_text())
    ranges = setup["outside_joint_details"]
    checks = dict(joints_within_feedback_limits=not ranges,
                  read_sweeps_within_period=max(r["read_s"] for r in live) < CONTROL_DT,
                  samples_within_two_periods=float(max(np.diff([r["t"] for r in live]))) < 2*CONTROL_DT)
    checks.update(trajectory_checks(trace, fault, setup["rate"]))
    summary = dict(controller=setup["controller"], sdk_version=setup["sdk_version"], real_samples=len(live), physical_setpoints_sent=0,
                   j2_zero_tolerance_deg=setup["j2_zero_tolerance_deg"], j3_zero_tolerance_deg=setup["j3_zero_tolerance_deg"],
                   initial_q_deg=np.rad2deg(live[0]["q_rad"]).round(4).tolist(),
                   initial_tcp_fk_mm=np.round(np.array(live[0]["tcp_fk_m"])*1000,2).tolist(),
                   outside_joint_numbers=[r["joint"] for r in ranges], outside_joint_details=ranges,
                   tolerated_zero_readings=setup["tolerated_zero_readings"],
                   sdk_rehearsal_fault=fault,
                   min_simulated_z_displacement_mm=(min(0., min(r["xyz_displacement_mm"][2] for r in trace))
                                                    if trace else None),
                   max_simulated_z_displacement_mm=(max(0., max(r["xyz_displacement_mm"][2] for r in trace))
                                                    if trace else None),
                   final_simulated_tail_max_mm=(max(r["error_mm"] for r in trace[-round(setup["rate"]):])
                                                if trace and fault is None else None),
                   median_register_sweep_ms=float(np.median([r["read_s"] for r in live])*1000),
                   checks=checks, passed=all(checks.values()))
    return summary, trace


def _format_limit_failure(axis, samples):
    low, high = axis["measured_deg"]
    allowed_low, allowed_high = axis["allowed_deg"]
    excess = max(allowed_low - low, high - allowed_high, 0.)
    return (f"J{axis['joint']} 实测/Measured {low:.6f}…{high:.6f}° · "
            f"允许/Allowed {allowed_low:.6f}…{allowed_high:.6f}° · "
            f"越界帧数 {axis['outside_frames']}/{samples} · 最大越界 {excess:.6f}°")


def main():
    parser = CommandParser(training_version=__version__, description=__doc__)
    parser.add_argument("--weights", type=Path, help="回放用 PPO 权重 / optional PPO checkpoint to export for this replay")
    parser.add_argument("--actor", type=Path, help="真机推理权重 / TorchScript actor used by the hardware SDK")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="机械臂配置 / Arm profile YAML")
    parser.add_argument("--reader-python", type=Path, default=READER_PYTHON, help="硬件解释器 / Hardware Python")
    parser.add_argument("--output", type=Path, required=True, help="新报告路径 / New report path")
    parser.add_argument("--from-capture", type=Path, help="离线回放编码器记录 / offline replay of an existing encoder capture")
    add_zero_tolerance_arguments(parser)
    parser.add_argument("--json", action="store_true", help="向标准输出写 JSON / Write summary JSON to stdout")
    args = parser.parse_args()
    args.config = config_path(args.config)
    profile = load_config(args.config)
    if args.actor and args.weights:
        parser.error("权重参数二选一 / Choose either --actor or --weights")
    if args.output.exists():
        parser.error("请选择新的报告路径 / Choose a new report path")
    torch.set_num_threads(1)
    if args.from_capture:
        capture = json.loads(args.from_capture.read_text())
        if capture.get("arm", "rs") != profile.arm:
            parser.error("采样和配置的型号不符 / Encoder capture does not match the selected arm")
        live = capture["live_shadow"]
        if len(live) != HORIZON:
            parser.error("需要 120 帧编码器数据 / Expected 120 encoder samples")
    else:
        live = read_shadow(args.config, args.reader_python)
    with TemporaryDirectory() as tmp:
        actor = args.actor or profile.actor
        if args.weights is not None:
            actor = Path(tmp) / "actor.pt"
            export_actor(args.weights, actor)
        summary, simulated = evaluate_capture(live, args.config, args.reader_python, actor,
                                              j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                                              j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
        actor_digest = hashlib.sha256(actor.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    weights = args.weights or (None if args.actor else bundled_checkpoint(profile.arm))
    report = dict(arm=profile.arm, encoder_source=str(args.from_capture) if args.from_capture else "live", timestamp=time.time(), policy_sha256=hashlib.sha256(weights.read_bytes()).hexdigest() if weights and weights.is_file() else None,
                  rehearsal_actor_sha256=actor_digest,
                  rehearsal_model=f"installed hybrid SDK / RRT-Connect + PolicyIK, {profile.arm_control_mode}, MuJoCo plant",
                  offset_m=OFFSET.tolist(), summary=summary, live_shadow=live,
                  simulated_from_last_measurement=simulated)
    payload = json.dumps(report, allow_nan=False)
    with args.output.open("x") as out:
        out.write(payload)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        status = "通过/Passed" if summary["passed"] else "失败/Failed"
        source = "离线回放/Replay" if args.from_capture else "实时只读/Live read-only"
        print(f"预检/Preflight {status} · {source} · 采样/Samples {len(live)} · 真机指令/Physical setpoints 0")
        if summary["final_simulated_tail_max_mm"] is not None:
            print(f"仿真最大上移 {summary['max_simulated_z_displacement_mm']:.3f} mm · "
                  f"最后一秒最大误差 {summary['final_simulated_tail_max_mm']:.3f} mm")
        failed = [name for name, passed in summary["checks"].items() if not passed]
        skipped = summary["sdk_rehearsal_fault"] == "measured_joints_outside_limits"
        if skipped:
            # Report the initial rejection once. No simulated motion was attempted.
            failed = [name for name in failed if name != "sdk_rehearsal_complete"]
        if failed:
            labels = {
                "joints_within_feedback_limits": "关节反馈/Joint limits",
                "read_sweeps_within_period": "读取时长/Read time",
                "samples_within_two_periods": "采样间隔/Sample interval",
                "sdk_rehearsal_complete": "回放完成/Replay completion",
                "no_model_contact": "碰撞/Contact",
                "no_downward_excursion_over_1mm": "下沉/Downward travel",
                "no_upward_excursion_over_6mm": "上移/Upward travel",
                "lateral_excursion_within_2mm": "侧移/Lateral travel",
                "final_second_within_1mm": "末段误差/Final error",
            }
            print("未通过/Failed ·", ", ".join(labels[name] for name in failed))
        for axis in summary["outside_joint_details"]:
            print(_format_limit_failure(axis, len(live)))
        if skipped:
            print("起始反馈越界，已跳过 5 mm 仿真 / Lift replay skipped due to joint limits")
        elif summary["sdk_rehearsal_fault"]:
            print("回放故障/Replay fault ·", short_reason(summary["sdk_rehearsal_fault"]))
        print("报告/Report ·", args.output)
    if not summary["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
