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

### Dynamics profiles and calibration files

Install the feedforward dependency once to use calibrated dynamics or gravity feedforward.

```bash
.venv-hardware/bin/python -m pip install -e "./rebot_policyik_sdk[dynamics]"
```

**Calibrated pose control (example 10)**

After identification, stop the controller and replace the previous pair in [config/rs_calibration/](config/rs_calibration/) (RS) or [config/dm_calibration/](config/dm_calibration/) (DM) with one URDF and one joint dynamics YAML from the same run. Keep the original export names. The example loads the pair at startup and prints both paths and the active control mode.

```bash
# RS (default)
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py --check-only
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py

# DM (loads config/dm_calibration/, POS_VEL control)
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py --config rebotarm_dm_dynamics.yaml --check-only
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py --config rebotarm_dm_dynamics.yaml
```

Use `--check-only` to load and validate the calibration files offline. In a hardware session, targets and homing work as in example 7. You can also pass `--config rebotarm_rs_dynamics.yaml` or `--config rebotarm_dm_dynamics.yaml` directly to example 7.

RS MIT gains and low-speed smoothness parameters (`tracking_gains.kp/kd`, `friction_scale`, `ki_scale`, `ripple_scale`) are configured in [rebotarm_rs_dynamics.yaml](config/rebotarm_rs_dynamics.yaml) and take effect on restart. RS runs a **250 Hz fixed-phase, send-first MIT loop** to avoid 1 Mbps CAN saturation, with single-unit multi-harmonic cogging feedforward (`full_dynamic_ripple`) phase-locked to the extrapolated rotor angle. [RS dynamics profile](config/rebotarm_rs_dynamics.yaml) · [DM dynamics profile](config/rebotarm_dm_dynamics.yaml)

**RS ripple calibration & continuous trajectory demos (examples 11–13)**

```bash
# Example 13: Single-unit multi-harmonic RS cogging ripple calibration (writes config/rs_calibration/joint_dynamics.yaml)
.venv-hardware/bin/python examples/13_rs_ripple_calibrate.py --check-only
.venv-hardware/bin/python examples/13_rs_ripple_calibrate.py --joints 1 2 3 4 5 6

# Example 11: Six-axis continuous C2 spline TCP sweep (supports --max-joint-speed-deg-s, --axes, --log-csv)
.venv-hardware/bin/python examples/11_tcp_6axis_sweep.py --max-joint-speed-deg-s 15 --axes x z --repeats-per-axis 1

# Example 12: Continuous TCP-pivot orientation & cone-orbit demo
.venv-hardware/bin/python examples/12_tcp_point_orbit.py
```

See the full engineering roadmap and hardware measurements in [Development notes & technical roadmap](docs/development-notes.en.md#technical-roadmap-and-hardware-optimization).

### DM position–velocity control

```bash
.venv-hardware/bin/python examples/7_arm_ik_control.py --config rebotarm_dm.yaml
```

DM uses `POS_VEL` by default for six-axis IK, holding and homing (both [rebotarm_dm.yaml](config/rebotarm_dm.yaml) and [rebotarm_dm_dynamics.yaml](config/rebotarm_dm_dynamics.yaml) set `arm_control_mode: posvel`). The base DM profile configures the inner position and velocity loops and each joint’s speed limit under `joints[].pos_vel`. Each command carries only a target angle and a speed limit. The calibrated DM dynamics files in [config/dm_calibration/](config/dm_calibration/) supply the gravity model for example 9 (MIT hand guiding) and can be verified offline with example 10 `--check-only`. [DM profile](config/rebotarm_dm.yaml) · [DM calibration directory](config/dm_calibration/) · [Development notes](docs/development-notes.en.md#dynamics-profiles-and-gains)

DM accepts J2 zero-position readings up to +2° by default. The initial hold target is capped at 0°. The controller collision-checks the sweep from the measured angle to the hold target. Parking settle confirmation checks that each measured joint angle is within ±2° of its configured `home_deg` target (`[0, -1, -1, 0, 0, 0]°` on DM).

### Hand guiding with gravity compensation

Example 9 starts a separate MIT session for either arm and computes the joint gravity torques `g(q)` from the six measured angles and sends them as MIT feedforward. Feedback and gravity torques update at 30 Hz. MIT commands stream at 250 Hz by default on RS and 500 Hz on DM. Support the unloaded arm at startup. After taking over at the measured pose, the controller blends from holding gains to compliant gains over 0.5 s. The joint references then follow the arm as you guide it by hand. Compensation depends on the model and load. Support the arm and keep its path clear. [Example code](examples/9_gravity_compensation.py) · [Seeed reference implementation](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/reBotArm_control_py/controllers/gravity_compensation.py)

```bash
.venv-hardware/bin/python examples/9_gravity_compensation.py --config rebotarm_rs_dynamics.yaml
```

Enter `tau` to show the six model feedforward torques in N·m, `hold` to hold the current posture, or `guide` to resume hand guiding. With the arm still and the return path clear, enter `q` to park the selected arm (examples default to a 45°/s per-joint homing cap) and disable after settling. Hand guiding uses the compliance gains under `gravity_compensation` in the base device profile. Holding restores the selected profile’s per-joint MIT gains. To use the calibrated DM gravity model from [config/dm_calibration/](config/dm_calibration/) and MIT holding gains on DM, install the feedforward dependency and pass `--config rebotarm_dm_dynamics.yaml` to example 9.

Hand guiding and stationary hold use the measured joint angles directly. On `q`, the controller plans the return within the URDF joint ranges. If the measured pose is outside the homing range, the controller holds it and reports the reason.

If a software error occurs during guiding or homing, the controller holds the current posture when all six readings remain valid and a safe hold command can be sent. The terminal displays the reason. Enter `guide` to resume paused guiding or `q` to retry paused homing. If feedback expires, a drive faults, or the controller cannot safely sustain the hold, it requests drive disable.

### Migrate an existing Seeed example 7 application

Activate the application's Python environment and run `python -m pip install -e ./rebot_policyik_sdk` from this repository's root. Change the import prefix from `reBotArm_control_py` to `rebot_policyik_sdk` in the six-axis IK script.

```python
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
```

`RebotArm()` reads this project's arm selector. If your application passes a hardware YAML explicitly, point it to the corresponding project profile. Continue using `ctrl.start()`, `ctrl.move_to_ik(...)` and `ctrl.end()`. Compatibility covers the six-axis pose interface in example 7, with MIT on RS and position–velocity control on DM by default. The application manages the gripper separately. [Complete example](examples/7_arm_ik_control.py)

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
