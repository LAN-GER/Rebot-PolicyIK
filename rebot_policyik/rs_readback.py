"""Read fresh B601 joint positions with the project hardware configuration, writing JSON lines only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from rebot_policyik_sdk.cli import run_cli
from motorbridge import Controller
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--samples", type=int, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)

    if cfg.arm == "dm":
        from rebot_policyik_sdk.rs_bus import DMBus
        bus = DMBus(cfg)
        try:
            bus.connect()
            deadline = time.monotonic()
            for _ in range(args.samples):
                time.sleep(max(0, deadline - time.monotonic()))
                start = time.monotonic()
                stamp, q = bus.measured_start(None, "DM read-only capture")
                print(json.dumps(dict(t=stamp, read_s=time.monotonic()-start, q_rad=q.tolist())), flush=True)
                deadline = max(deadline + 1/30, time.monotonic())
        finally:
            bus.close()
        return

    controllers, motors = [], []
    try:
        # Independent handles let the six position-register queries run concurrently.
        for j in cfg.joints:
            bus = Controller(cfg.channel)
            controllers.append(bus)
            motors.append(bus.add_robstride_motor(j.motor_id, j.feedback_id, j.model))
        with ThreadPoolExecutor(max_workers=6) as readers:
            def read_position(motor):
                return motor.robstride_get_param_f32(0x7019, 100)
            deadline = time.monotonic()
            for _ in range(args.samples):
                time.sleep(max(0, deadline - time.monotonic()))
                start = time.monotonic()
                q = list(readers.map(read_position, motors))
                end = time.monotonic()
                print(json.dumps(dict(t=(start + end) / 2, read_s=end-start, q_rad=q),
                                 allow_nan=False), flush=True)
                deadline = max(deadline + 1 / 30, end)
    finally:
        # RebotArm.disconnect() also disables motors. Only release these reader handles.
        for motor in motors:
            motor.close()
        for bus in controllers:
            bus.close()


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
