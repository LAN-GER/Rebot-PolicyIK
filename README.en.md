# Rebot-PolicyIK

[简体中文](README.md) · English

Rebot-PolicyIK provides six-axis inverse kinematics for the reBot B601-RS and B601-DM. Give it a target position or pose in the base frame. RRT-Connect plans a collision-checked path for the whole arm, then PolicyIK uses joint feedback to refine the endpoint. The repository includes a pretrained PPO policy for each arm, ready to run in MuJoCo.

**Versions**　Training and simulation 0.1.0 · Hardware SDK 0.6.0

## Quick start in simulation

On a Linux x86-64 graphical desktop with uv installed, run these commands from the repository root.

```bash
uv sync --frozen --python 3.12
.venv/bin/python -m rebot_policyik.sim_xyz
```

The simulator starts with RS by default. In the terminal that opened the window, enter `0.48 -0.04 0.38` and press Enter. These are absolute base-frame XYZ coordinates in metres. Enter another goal after arrival, or type `q` to park the simulated arm and quit.

**To switch arms**, set `hardware_yaml` to `rebotarm_rs.yaml` or `rebotarm_dm.yaml` and restart the command. Simulation, training and the hardware examples all use this selector. For a single run, pass `--config rebotarm_dm.yaml`. [Arm selector](config/rebotarm.yaml)

## Compare the controllers live

```bash
./compare-ik.sh --interactive
```

Enter an XYZ goal in the terminal. The left arm uses Pinocchio position IK and the right arm uses RRT-Connect + PolicyIK. Enter successive goals to compare paths and endpoint errors. The comparison requires Pinocchio for Python 3.12. If it is installed in another compatible environment, set `PINOCCHIO_SITE` to the site-packages directory containing `pinocchio/`.

## Use the hardware SDK

Install the SDK from the repository root. RS defaults to SocketCAN on `can0`. DM defaults to a serial bridge on `/dev/ttyACM0`. Check the arm profile and channel, and allow clearance for motion and parking. DM has been tested in simulation and with memory-backed drives. Physical DM validation is pending. [RS profile](config/rebotarm_rs.yaml) · [DM profile](config/rebotarm_dm.yaml)

```bash
python3.10 -m venv .venv-hardware
.venv-hardware/bin/python -m pip install -e ./rebot_policyik_sdk
```

The read-only preflight samples all six encoders and rehearses a 5 mm lift on simulated motors. The hardware example starts when the check passes.

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow \
  --output "runs/shadow-$(date +%Y%m%d-%H%M%S).json" && \
.venv-hardware/bin/python examples/7_arm_ik_control.py
```

- **Enter a goal.** `x y z` keeps the current tool orientation. `x y z roll pitch yaw` sets the complete pose. Use metres and radians. For free tool orientation, use the [position-only example](examples/policyik_xyz.py).
- **Inspect the arm.** `state` shows the six joint angles. `end_state` shows the tool pose. After a recoverable rejection the terminal reports the reason and the arm holds while waiting for another goal.
- **Exit.** Enter `q` to plan the return to park. The drives disable after settling. If parking is blocked and a hold can be maintained, clear the path and enter `q` to retry. Support the arm before entering `disable` to disable manually.

### Migrate an existing Seeed example 7 application

Activate the application's Python environment and run `python -m pip install -e ./rebot_policyik_sdk` from this repository's root. Change the import prefix from `reBotArm_control_py` to `rebot_policyik_sdk` in the six-axis IK script.

```python
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
```

`RebotArm()` reads this project's arm selector. If your application passes a hardware YAML explicitly, point it to the corresponding project profile. Continue using `ctrl.start()`, `ctrl.move_to_ik(...)` and `ctrl.end()`. Compatibility covers the six-axis MIT pose interface in example 7. The application manages the gripper separately. [Complete example](examples/7_arm_ik_control.py)

## Train and evaluate

Resume the RS policy with four parallel environments in one window, then evaluate the checkpoint produced by that run. Choose a fresh training output directory.

```bash
.venv/bin/python -m rebot_policyik.train --config rebotarm_rs.yaml \
  --resume models/rs/b601_rs_ppo.zip --parallel --envs 4 --render \
  --steps 16384 --out runs/rs-next
.venv/bin/python -m rebot_policyik.evaluate runs/rs-next/policy.zip \
  --config rebotarm_rs.yaml --episodes 32 --tolerance 0.001
```

For DM, use `rebotarm_dm.yaml` and `models/dm/b601_dm_ppo.zip`, and update the run paths in both commands. Omit `--resume` to train from scratch.

[Development notes and experiment results](docs/development-notes.en.md) · [Model provenance](models/THIRD_PARTY_MODELS.md)
