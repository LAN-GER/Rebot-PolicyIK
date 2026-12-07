"""Read fresh RS position registers with Seeed's hardware Python, writing JSON lines only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

from motorbridge import Controller


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sdk", type=Path)
    p.add_argument("--samples", type=int, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.sdk.resolve()))
    from reBotArm_control_py.actuator.rebotarm import load_cfg
    cfg = load_cfg("rebotarm_rs.yaml")
    names = cfg["groups"]["arm"]["joints"]
    by_name = {joint.name: joint for joint in cfg["joints"]}
    joints = [by_name[n] for n in names]
    if names != [f"joint{i}" for i in range(1, 7)] or any(j.vendor != "robstride" for j in joints):
        raise ValueError("Expected six ordered RobStride arm joints in the selected Seeed config")

    controllers, motors = [], []
    try:
        # Independent handles let the six position-register queries run concurrently.
        for j in joints:
            bus = Controller(cfg["channel"])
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
    main()
