"""Evaluate a PolicyIK proposal from real RS encoders without issuing motor setpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np
import torch

from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.servo_io import ZERO_FEEDBACK_TOLERANCE_DEG, add_zero_tolerance_arguments
from .env import CONTROL_DT, HORIZON, MODEL_PATH
from .verify_seeed import export_actor, trajectory_checks

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "runs/rs-servo-16k/policy.zip"
DEFAULT_ACTOR = ROOT / "rebot_policyik_sdk/b601_rs.pt"
READER_PYTHON = ROOT / ".venv-hardware/bin/python"
OFFSET = np.array([0., 0., .005])  # requested first trial, in base-frame metres


def read_shadow(config, reader):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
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


def evaluate_capture(live, config, reader, actor, *, j2_zero_tolerance_deg=ZERO_FEEDBACK_TOLERANCE_DEG,
                     j3_zero_tolerance_deg=ZERO_FEEDBACK_TOLERANCE_DEG):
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
                   final_simulated_tail_max_mm=(max(r["error_mm"] for r in trace[-round(setup["rate"]):])
                                                if trace and fault is None else None),
                   median_register_sweep_ms=float(np.median([r["read_s"] for r in live])*1000),
                   checks=checks, passed=all(checks.values()))
    return summary, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--actor", type=Path, help="TorchScript actor used by the hardware SDK")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reader-python", type=Path, default=READER_PYTHON)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-capture", type=Path, help="offline replay of an existing encoder capture")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    torch.set_num_threads(1)
    if args.from_capture:
        live = json.loads(args.from_capture.read_text())["live_shadow"]
        if len(live) != HORIZON:
            parser.error("Expected 120 encoder samples")
    else:
        live = read_shadow(args.config, args.reader_python)
    with TemporaryDirectory() as tmp:
        actor = args.actor or DEFAULT_ACTOR
        if args.actor is None and args.weights.resolve() != DEFAULT_MODEL.resolve():
            actor = Path(tmp) / "actor.pt"
            export_actor(args.weights, actor)
        summary, simulated = evaluate_capture(live, args.config, args.reader_python, actor,
                                              j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                                              j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
        actor_digest = hashlib.sha256(actor.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report = dict(encoder_source=str(args.from_capture) if args.from_capture else "live", timestamp=time.time(), policy_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                  rehearsal_actor_sha256=actor_digest,
                  rehearsal_model="installed hybrid SDK / RRT-Connect + PolicyIK, project RS MIT config, MuJoCo plant",
                  offset_m=OFFSET.tolist(), summary=summary, live_shadow=live,
                  simulated_from_last_measurement=simulated)
    payload = json.dumps(report, allow_nan=False)
    with args.output.open("x") as out:
        out.write(payload)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not summary["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
