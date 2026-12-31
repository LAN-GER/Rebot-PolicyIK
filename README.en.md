# Rebot-PolicyIK

![PolicyIK inverse kinematics for the B601-RS and B601-DM, showing six joints and the end-effector path to the target](docs/assets/policyik-cover.png)

<p align="center">
  <img src="https://img.shields.io/badge/PolicyIK-v0.1.0-E43824.svg" alt="PolicyIK training and simulation v0.1.0" />
  <img src="https://img.shields.io/badge/MuJoCo-3.8.1-teal.svg" alt="MuJoCo 3.8.1" />
  <img src="https://img.shields.io/badge/Python-3.12%20%2F%203.10-blue.svg" alt="Python 3.12 / 3.10" title="Python 3.12 for training and simulation, Python 3.10 for the hardware SDK examples" />
  <img src="https://img.shields.io/badge/SDK-v0.6.0-brightgreen.svg" alt="Hardware SDK v0.6.0" />
  <br />
  <img src="https://img.shields.io/badge/Platform-Linux%20x86--64-orange.svg" alt="Linux x86-64" />
</p>

<p align="center"><strong>MuJoCo Simulation · RRT-Connect · 6D PolicyIK · MIT Control · Auto Calibration</strong></p>

[简体中文](README.md) · English

Rebot-PolicyIK provides six-axis inverse kinematics for the reBot B601-RS and B601-DM. Give it a target position or pose in the base frame. RRT-Connect plans a collision-checked path for the whole arm, then PolicyIK uses joint feedback to refine the endpoint. Each arm comes with separate PPO policies for free-orientation XYZ and full pose control.

**Dynamics feedforward**　RS and DM now use Pinocchio directly for gravity and inverse dynamics. SDK installation no longer downloads the identification tools. All reported metrics matched the previous implementation in [12 MuJoCo comparisons](docs/development-notes.en.md#pinocchio-feedforward-validation).

**Pose control update**　RS and DM can now apply 6D PPO corrections during final deceleration to reduce stop-and-restart motion. [Changes since the previous revision and 24 simulation runs](docs/development-notes.en.md#pose-control-comparison)

## Quick start in simulation

On a Linux x86-64 graphical desktop with uv installed, run these commands from the repository root.

```bash
uv sync --frozen --python 3.12
.venv/bin/python -m rebot_policyik.sim_xyz
```

The simulator starts with RS by default. In the terminal that opened the window, enter `0.48 -0.04 0.38` and press Enter. These are absolute base-frame XYZ coordinates in metres. Enter another goal after arrival, or type `q` to park the simulated arm and quit.

The replay shows RS and DM side by side. After the first goal, both arms move to `0.32 0.30 0.56` and then `0.38 -0.28 0.24` before parking. In the GIF, a red dot marks the goal and a white line traces the tool path.

![RS and DM reaching three XYZ goals in MuJoCo and returning to park](docs/assets/sim-xyz.gif)

**To switch arms**, set `hardware_yaml` to `rebotarm_rs.yaml` or `rebotarm_dm.yaml` and restart the command. Simulation, training and the hardware examples all use this selector. For a single run, pass `--config rebotarm_dm.yaml`. [Arm selector](config/rebotarm.yaml)

## Compare the controllers live

```bash
./compare-ik.sh --interactive
```

Enter an XYZ goal in the terminal. The left arm uses Pinocchio position IK and the right arm uses RRT-Connect + PolicyIK. Enter successive goals to compare paths and endpoint errors. The comparison requires Pinocchio for Python 3.12. If it is installed in another compatible environment, set `PINOCCHIO_SITE` to the site-packages directory containing `pinocchio/`.

The replay shows RS first, then DM. The plot tracks tool position error in millimetres on a logarithmic scale. White follows Pinocchio on the left and red follows RRT-Connect + PolicyIK on the right.

![Pinocchio and PolicyIK paths and tool errors on RS and DM](docs/assets/compare-ik.gif)

## Use the hardware SDK

Install the SDK from the repository root. RS defaults to SocketCAN on `can0`. DM defaults to a serial bridge on `/dev/ttyACM0`. Check the arm profile and channel, and allow clearance for motion and parking. Both RS and DM have been validated on physical hardware in calibrated MIT mode. [RS profile](config/rebotarm_rs.yaml) · [DM profile](config/rebotarm_dm.yaml)

```bash
python3.10 -m venv .venv-hardware
.venv-hardware/bin/python -m pip install -e ./rebot_policyik_sdk
```

> **Recommended hardware calibration & bring-up order:** ① Calibrate motor mechanical zeros → ② Export and load the identified URDF and verify offline → ③ Run **Example 13** (single-unit multi-harmonic cogging calibration) → ④ Run **Example 14** (Stage 2A friction/ripple phase lock-in + Stage 2B MIT auto-tuning) → ⑤ *(Optional, temporary H30MINI IMU)* Run 1-minute offline modal calibration to generate `modal_shaper.yaml` (detach IMU afterward) → ⑥ Run the read-only preflight check, then launch **Examples 10 / 9 / 11 / 12**.
> *Re-calibration cheat sheet: after re-zeroing encoders re-run ③→④(`--skip-gains`); after changing gripper/payload re-run ②→④→⑤; after changing desk/mount re-run ⑤ only.*

### Dynamics profiles and calibration files

Both hardware profiles load their calibration through `calibration_dir`, using calibrated URDFs exported by the upstream [Parameter-Identification](https://github.com/hopcan/Parameter-Identification) repository. The SDK calls [Pinocchio](rebot_policyik_sdk/dynamics.py) directly for gravity compensation and inverse dynamics (RNEA). It adds friction and cogging compensation according to the control stage. Identification tools are only needed to produce the URDF offline. [RS profile](config/rebotarm_rs.yaml) · [DM profile](config/rebotarm_dm.yaml)

1. Run dynamics identification with [Parameter-Identification](https://github.com/hopcan/Parameter-Identification) and stop any active controller.
2. Place the **single exported calibrated URDF** (with identified inertial properties and `<dynamics friction>` embedded) into [config/rs_calibration/](config/rs_calibration/) for RS or [config/dm_calibration/](config/dm_calibration/) for DM, replacing the previous file (keep the original export name; meshes, MJCFs, and reports do not need to be copied).
3. Verify the loaded URDF and control mode offline with `--check-only` before connecting to the motors:

```bash
# RS (default via config/rebotarm.yaml -> rebotarm_rs.yaml)
.venv-hardware/bin/python examples/10_policyIK_pose.py --check-only

# DM (loads config/dm_calibration/, MIT control with calibrated dynamics FF)
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml --check-only
```

### Single-unit ripple calibration & MIT auto-tuning (examples 13 & 14)

After loading a new arm's calibrated URDF, calibrate motor-specific parameters before running pose and trajectory demos:

1. **Example 13 (single-unit multi-harmonic cogging calibration, recommended):** Sweeps joints gently in a collision-free posture and writes `<torque_ripple>` tags directly into the calibrated URDF (both RS and DM also run the online `RipplePhaseGuard`; **always re-run after re-zeroing encoders**).
2. **Example 14 (two-stage MIT auto-tuner):** Computes physics-based initial gains from the identified URDF, runs Stage 2A live lock-in for per-axis `friction_scale`, `ripple_scale`, and `ripple_lead_s`, and runs Stage 2B guarded closed-loop trials to tune `kp / kd`, writing back to `config/rebotarm_*.yaml` with a `.bak` backup (pass `--skip-gains` to recalibrate friction/ripple only).
3. **Offline IMU modal shaper calibration (optional, zero runtime IMU dependency):** Temporarily mount an H30MINI IMU for a ~1-minute impulse ringdown calibration that writes `config/<arm>_calibration/modal_shaper.yaml`, enabling pose-scheduled 3-impulse EI input shaping across linear and continuous trajectories (detach IMU after calibration).

```bash
# 1. Example 13: Single-unit multi-harmonic cogging ripple calibration
.venv-hardware/bin/python examples/13_ripple_calibrate.py --check-only
.venv-hardware/bin/python examples/13_ripple_calibrate.py --joints 1 2 3 4 5 6
# For DM, pass --config rebotarm_dm.yaml
.venv-hardware/bin/python examples/13_ripple_calibrate.py --config rebotarm_dm.yaml --check-only
.venv-hardware/bin/python examples/13_ripple_calibrate.py --config rebotarm_dm.yaml --joints 1 2 3 4 5 6

# 2. Example 14: Two-stage automatic MIT gain & friction tuner
# Offline physics-based initial estimate only (add --apply to write initial estimates)
.venv-hardware/bin/python examples/14_mit_autotune.py --offline-only
.venv-hardware/bin/python examples/14_mit_autotune.py --config rebotarm_dm.yaml --check-only
# Live hardware auto-tune (--dry-run skips YAML write; --skip-gains runs Stage 2A lock-in only)
.venv-hardware/bin/python examples/14_mit_autotune.py --from-current --dry-run
.venv-hardware/bin/python examples/14_mit_autotune.py --config rebotarm_dm.yaml --skip-gains

# 3. (Optional) Offline IMU modal calibration & full-workspace audit (detach IMU afterward)
.venv-hardware/bin/python tools/imu_vibration_diag.py --calibrate-modal --config rebotarm_rs.yaml --imu-port auto
.venv-hardware/bin/python tools/imu_vibration_diag.py --run-full-audit --config rebotarm_rs.yaml --imu-port auto
```

RS MIT gains (`joints[].kp/kd`) and low-speed smoothness parameters (`friction_scale`, `ki_scale`, `ripple_scale`) live in [rebotarm_rs.yaml](config/rebotarm_rs.yaml) and take effect on restart. RS runs a **250 Hz fixed-phase, send-first MIT loop** to avoid 1 Mbps CAN saturation, with rotor-angle phase-locked `full_dynamic_ripple`. See the full engineering roadmap and hardware measurements in [Development notes & technical roadmap](docs/development-notes.en.md#technical-roadmap-and-hardware-optimization).

### Preflight check and hardware control demos (examples 10–12)

Once the calibrated URDF is loaded and Example 14 tuning is complete, run the read-only preflight check. It samples all six encoders and rehearses a 5 mm lift on simulated motors. The replay below uses recorded RS encoder data; the red line tracks simulated Z displacement.

![Simulated RS displacement and tool error during the 5 mm lift](docs/assets/shadow-lift.gif)

When the preflight check passes, launch **Example 10** (6D pose & Cartesian linear control):

```bash
# RS (default)
.venv/bin/python -m rebot_policyik.hardware_shadow \
  --output "runs/shadow-$(date +%Y%m%d-%H%M%S).json" && \
.venv-hardware/bin/python examples/10_policyIK_pose.py

# DM
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml
```

- **Enter a goal.** `x y z` keeps the current tool orientation; `x y z roll pitch yaw` sets the complete pose. Prefix with `lin` (`lin x y z [roll pitch yaw]`) for a **collision-checked Cartesian straight-line move** (`arm.move_linear_pose(...)` / `ctrl.move_linear_pose(...)` in the SDK). Use metres and radians. For free tool orientation, use the [position-only example](examples/policyik_xyz.py).
- **Inspect the arm.** `state` shows the six joint angles. `end_state` shows the tool pose. After a recoverable rejection the terminal reports the reason and the arm holds while waiting for another goal.
- **Exit.** Enter `q` to plan the return to park. The drives disable after settling. If parking is blocked and a hold can be maintained, clear the path and enter `q` to retry. Support the arm before entering `disable` to disable manually.

Example 10 gives each target 60 s by default. The per-joint reference speed caps are 40°/s for the path, 5°/s for refinement and 45°/s for parking. `--max-joint-speed-deg-s` sets the path cap (`0 < v ≤ 90°/s`) and also caps refinement at the lower of that value and 5°/s. Use `--timeout` to change the target timeout.

Example 10 can blend **6D PolicyIK PPO** corrections during final deceleration. Within the 6 mm local region, the controller checks speed and persistent tracking error before starting a correction. It skips refinement if the path reaches tolerance directly. Examples 11 and 12 use this behavior for their center move and keep their existing splines afterward.

| Example 10 option | Behavior |
| --- | --- |
| Default | Print a hold confirmation on arrival. Enter `end_state` for the measured pose. |
| `--details` | Show elapsed time, pose errors, PPO evaluations and blended corrections on one line. |
| `--verbose` | Show configuration, per-axis tracking errors and velocity and torque changes at handoff. |
| `--no-pose-blend` | Wait for the path to finish before applying 6D PPO corrections if needed. |

Sample `--details` output

```text
已到位，保持位置 / Holding · 6.81 s · 误差 0.30 mm / 0.02° · PPO 48（融合 11）
```

**Continuous trajectory demos (examples 11 & 12):** After calibration and pose verification, run Examples 11 and 12 to test continuous six-axis C2 spline tracking and smoothness:

```bash
# Example 11: Six-axis continuous C2 spline TCP sweep (supports --max-joint-speed-deg-s, --axes, --log-csv)
.venv-hardware/bin/python examples/11_tcp_6axis_sweep.py --max-joint-speed-deg-s 15 --axes x z --repeats-per-axis 1

# Example 12: Continuous TCP-pivot orientation & cone-orbit demo (RS / DM)
.venv-hardware/bin/python examples/12_tcp_point_orbit.py
.venv-hardware/bin/python examples/12_tcp_point_orbit.py --config rebotarm_dm.yaml --max-joint-speed-deg-s 45

# Example 15: Cartesian linear (lin) square drawing on front (YZ) & base (XY, vertical downward) planes (--cycles 0 loops until Ctrl+C)
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --check-only
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --log-csv runs/square.csv
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --wrist-240 on --log-csv runs/square_240_on.csv
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --wrist-240 off --log-csv runs/square_240_off.csv
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --j5-240-lead-ms 3 --j6-240-scale 0.75 --check-only
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --planes front base --cycles 0
```

Example 15 accepts `--log-csv` to record all six joints on new feedback (about 100 Hz during motion). The first 26 columns match examples 11 and 12. `t_s` is the logger's snapshot time. `step` identifies the plane, approach or edge, and cycle, e.g. `FRONT_START (c1)` or `BASE_E3 (c1)`. `q_ref` is the reference at snapshot time and `q_meas` is the measured angle. Angles are in rad, `dq` in rad/s, and `tau` in N·m. Logging stops before homing. `--check-only` writes no CSV.

`--wrist-240 on` uses the J5/J6 profile settings for order 240. `off` masks just those two terms for this run. Both explicit modes require identified, enabled order 240 terms on both joints. Omit the switch to tune just one joint. Per-joint options also work with `on` and conflict with `off`.

- `--j5-240-scale` and `--j6-240-scale` set absolute gains before high-frequency roll-off, from 0 (mute this order) to 1 (full URDF amplitude).
- `--j5-240-lead-ms` and `--j6-240-lead-ms` set absolute lead times for this order from 0 to 25 ms. Zero preserves feedback age compensation.

Omitted values keep their profile settings. Order 140, other joints, roll-off, phase protection and torque limits stay unchanged. Use `--check-only` to inspect the startup summary offline. Overrides apply to this process only. CSV columns are unchanged, so include the test settings in the filename.

Joint columns use suffixes `i` from 1 to 6. All timestamps use the host monotonic clock in seconds since logging started. The first 56 columns retain their order. The additional torque fields use the same send as `q_ref_sync_i`, sampled at feedback rate without torque interpolation.

| Column | Meaning |
| --- | --- |
| `t_feedback_s_i` | Host receipt time reconstructed by the SDK from MotorBridge frame age. The motor's internal sample time is unknown |
| `feedback_seq_i` | Per-joint feedback sequence. Repeated values indicate a cached sample |
| `t_ref_s_i` | Completion time of the last successful MIT send call for this joint at or before feedback receipt |
| `q_ref_sync_i` | Reference angle sent in that call |
| `q_ref_interp_i` | Continuous trajectory estimate at feedback receipt, linearly interpolated between adjacent sends |
| `tau_cmd_i` | Final torque argument to the MIT send call in N·m. See `tau_i` for feedback torque |
| `tau_ripple_i` | Total ripple contribution including offset in N·m |
| `tau_ripple_140_i`, `tau_ripple_240_i` | Individual contributions in N·m including lead, roll-off, guard and software limits |
| `ripple_guard_i` | Guard multiplier used on this send, zero when ripple calculation is bypassed |
| `tau_limited_i` | 1 if software clipped the total torque for this joint, 0 otherwise |

Each contribution is the difference in final command with and without the term on the same tick. Under saturation, individual contributions may no longer sum to the total. Drive-side quantization and limits are outside the host log.

For J5, deduplicate by `feedback_seq_5` and plot `q_ref_sync_5 - q_meas_5` against `t_feedback_s_5`. Use `q_ref_interp_5` to compare with the continuous trajectory. Missing history produces `nan` in the affected fields. For example, the last sample may lack a later send for interpolation. This alignment preserves bus and motor response delays.

[Compare staged and blended control offline](docs/development-notes.en.md#identified-mujoco-simulation) with the identified URDF and a simulated 100 g payload on each arm.

```bash
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --payload-kg 0.1
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml --payload-kg 0.1
```

Each arm carries a simulated 100 g load and moves to `0.3 0.3 0.3` while holding its initial orientation. The left controller waits until the path ends to refine the pose. The right can start during deceleration. In this run, both DM controllers reached the goal in 3.35 s without refinement.

![Staged and blended pose control on RS and DM with a simulated load](docs/assets/sim-pose.gif)

### DM MIT control

```bash
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml
```

DM uses **MIT mode** uniformly for six-axis IK, holding, hand guiding, and homing ([rebotarm_dm.yaml](config/rebotarm_dm.yaml) sets `arm_control_mode: mit`, `rate: 200` locked 2:1 to 100 Hz path feedback with send-first scheduling, and `calibration_dir: dm_calibration`). It loads [config/dm_calibration/reBot-DevArm_identified.urdf](config/dm_calibration/reBot-DevArm_identified.urdf) directly for rigid-body inverse dynamics (RNEA), per-axis `<dynamics friction>` Stribeck feedforward (`friction_scale`), and `<torque_ripple>` cogging feedforward, alongside spline velocity feedforward, host-side extra damping above Damiao's `5.0 Nm·s/rad` wire cap, and a gentle bounded integral term. [DM profile](config/rebotarm_dm.yaml) · [DM calibration directory](config/dm_calibration/) · [Development notes](docs/development-notes.en.md#dynamics-profiles-and-gains)

The DM profile accepts zero-position readings up to +2° for J2 and +3° for J3. Both joints have a 0° position command ceiling. On exit from pose control, DM targets `home_deg: [0, -1, -1, 0, 0, 0]` with a per-joint settling tolerance of `home_tolerance_deg: 5.0`, in degrees.

**RS parking** targets six zeros. Once all six zero commands have been sent, the controller waits up to 0.5 s for fresh feedback from every joint. Each axis must be within 1° of zero. A tighter configured tolerance takes precedence. Pose control also requires all axes to be at or below 0.05 rad/s. Example 9 confirms guided returns using fresh positions alone. If confirmation fails, the controller maintains a verified hold when possible and awaits operator input.

At six zeros the modeled RS Link2–Link5 gap is about 0.793 mm. Only this pair uses a minimum clearance of 0.5 mm. All other checked pairs retain their previous margins. Small wrist rotations or zero offsets can still trip the guard even within the encoder feedback limits.

#### Starting DM from a folded pose

Examples 10 and 12 check the initial pose automatically. When J3 starts **between −3° and +3°, inclusive**, the controller first tries a −1° hold or the measured angle if J3 is already farther unfolded. If the target lacks clearance, the controller tests a further lift in the model. It verifies the entire path before enabling the drives.

Takeover can only release existing contacts between `link2` and `link4` or between `link2` and `link5`. Each pair is checked again as soon as it separates. Normal control starts after J3 stays at or below −0.5° and full collision checks pass for 100 ms.

**Why can a parked arm fail the clearance check?** The error reports the modeled distance as `gap` and the required clearance as `margin`. For example, `gap=1.130 mm` means the modeled links are separated, but the gap falls short of the 1.500 mm margin. See [startup diagnostics and offline verification](docs/development-notes.en.md#dm-folded-startup-and-clearance-diagnostics).

### Hand guiding with gravity compensation

Example 9 starts a separate MIT session for either arm and computes the joint gravity torques `g(q)` from the six measured angles and calibrated gravity model, sending them as MIT feedforward. Guiding feedback and gravity torques update at 100 Hz; MIT commands stream at 250 Hz on RS and 200 Hz on DM. Support the unloaded arm at startup. After taking over at the measured pose, the controller blends from holding gains to compliant gains over 0.5 s. The joint references then follow the arm as you guide it by hand. Compensation depends on the model and load. Support the arm and keep its path clear. [Example code](examples/9_gravity_compensation.py) · [Seeed reference implementation](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/reBotArm_control_py/controllers/gravity_compensation.py)

```bash
# RS (default)
.venv-hardware/bin/python examples/9_gravity_compensation.py
# DM
.venv-hardware/bin/python examples/9_gravity_compensation.py --config rebotarm_dm.yaml
```

Enter `tau` to show the six model feedforward torques in N·m, `hold` to hold the current posture, or `guide` to resume hand guiding. With the arm still and the return path clear, enter `q` to return to park at a per-joint reference speed cap of 45°/s. Hand guiding uses the compliance gains under `gravity_compensation`, and holding restores the profile's per-joint MIT gains.

Hand guiding and stationary hold use the measured joint angles directly. Example 9 follows a direct quintic return from the measured pose to the configured parking pose. RS checks each new reference and the projected coasting motion during the return. A blocked step pauses the return and requests a hold without taking a detour. Supervise the return and check clearance along the path.

If a software error occurs during guiding or homing, the controller holds the current posture when all six readings remain valid and a safe hold command can be sent. The terminal displays the reason. Enter `guide` to resume paused guiding or `q` to retry paused homing. If feedback expires, a drive faults, or the controller cannot safely sustain the hold, it requests drive disable.

### Migrate an existing Seeed example 7 application

Activate the application's Python environment and run `python -m pip install -e ./rebot_policyik_sdk` from this repository's root. Change the import prefix from `reBotArm_control_py` to `rebot_policyik_sdk` in the six-axis IK script.

```python
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
```

`RebotArm()` reads this project's arm selector. If your application passes a hardware YAML explicitly, point it to the corresponding project profile. Continue using `ctrl.start()`, `ctrl.move_to_ik(...)` and `ctrl.end()`. Compatibility covers six-axis pose control, with calibrated MIT control on both RS and DM. The application manages the gripper separately. [Complete example](examples/10_policyIK_pose.py)

## Train and evaluate

**6D pose**　Example 10 uses `*_pose.pt` for inference. Resume the RS checkpoint for 20 updates in a fresh directory. For DM, use `--arm dm` and `models/dm/b601_dm_pose_ppo.pth`. [Training and evaluation](docs/development-notes.en.md#6d-pose-refinement)

```bash
.venv/bin/python -m rebot_policyik.train_pose --arm rs \
  --resume models/rs/b601_rs_pose_ppo.pth --updates 20 --out runs/pose-rs-next
```

The animation follows 48 evaluation steps of the local model with the bundled checkpoints. Each dot represents one task, with position error on the horizontal axis and orientation error on the vertical axis. White dots meet both limits of 1 mm and 1°. The count appears above each plot.

![At step 48 of local 6D evaluation, RS meets both limits in 977 of 1024 tasks and DM in 972](docs/assets/eval-pose.gif)

**Position only**　Resume the RS XYZ policy with four parallel environments in one window, then evaluate the checkpoint produced by that run.

```bash
.venv/bin/python -m rebot_policyik.train --config rebotarm_rs.yaml \
  --resume models/rs/b601_rs_ppo.zip --parallel --envs 4 --render \
  --steps 16384 --out runs/rs-next
.venv/bin/python -m rebot_policyik.evaluate runs/rs-next/policy.zip \
  --config rebotarm_rs.yaml --episodes 32 --tolerance 0.001
```

The replay shows four parallel environments as training resumes from the RS checkpoint, then the DM checkpoint. Each panel reports its own tool position error.

![Four parallel PPO environments for RS and DM](docs/assets/train-xyz.gif)

For DM, use `rebotarm_dm.yaml` and `models/dm/b601_dm_ppo.zip`, and update the run paths in both commands. Omit `--resume` to train from scratch.

The bundled XYZ policies each run one episode with seed `10005`. Each model samples its own goal. The log plot shows position error in millimetres for RS in white and DM in red. Values below 0.001 mm sit on the bottom line.

![Tool paths and position errors in a four-second XYZ evaluation episode for RS and DM](docs/assets/eval-xyz.gif)

## Repository structure

```text
rebot-PolicyIK/
├── config/                     # Arm selector and calibrated hardware profiles
│   ├── rebotarm.yaml           # Active arm selector (RS or DM profile)
│   ├── rebotarm_rs.yaml        # B601-RS 250 Hz MIT gains & dynamics FF profile
│   ├── rebotarm_dm.yaml        # B601-DM 200 Hz MIT gains & dynamics FF profile
│   ├── rs_calibration/         # Calibrated RS URDF (inertia, friction, ripple) & optional modal_shaper.yaml
│   └── dm_calibration/         # Calibrated DM URDF (inertia, friction, ripple) & optional modal_shaper.yaml
├── examples/                   # Hardware demos, calibration & auto-tuning scripts
│   ├── 9_gravity_compensation.py   # Example 9: MIT gravity-compensated hand guiding
│   ├── 10_policyIK_pose.py         # Example 10: 6D pose & Cartesian linear (lin) control
│   ├── 11_tcp_6axis_sweep.py       # Example 11: Six-axis continuous C2 spline TCP sweep
│   ├── 12_tcp_point_orbit.py       # Example 12: Continuous TCP-pivot orientation & cone orbit
│   ├── 13_ripple_calibrate.py      # Example 13: RS / DM single-unit cogging ripple calibration
│   ├── 14_mit_autotune.py          # Example 14: Two-stage automatic MIT gain & friction tuner
│   ├── 15_cartesian_square_lin.py  # Example 15: Cartesian linear (lin) front & base square drawing
│   └── policyik_xyz.py             # Free-orientation XYZ position control example
├── rebot_policyik_sdk/         # Standalone hardware control SDK (pip install -e)
│   ├── controller.py           # 250/200 Hz fixed-phase, send-first MIT control loop
│   ├── motion.py               # C2 S-curve / spline streaming, tail blending & safety guards
│   ├── motion_planner.py       # Numerical IK, direct-edge fast path & OMPL RRT-Connect
│   ├── policy.py / pose_io.py  # TorchScript actors and 6D refinement
│   ├── dynamics.py             # Pinocchio gravity and RNEA feedforward for RS and DM
│   ├── rs_bus.py               # RS (SocketCAN) / DM (serial bridge) MIT transport & checks
│   ├── rs_tracking.py          # URDF friction/ripple loaders, RS tracking & phase guard
│   ├── mit_autotune.py         # Two-stage offline physics estimator & closed-loop tuner
│   └── actuator.py / controllers.py  # Seeed example 7 compatibility wrappers
├── rebot_policyik/             # Offline training, evaluation & MuJoCo simulation (Python 3.12)
│   ├── train_pose.py           # 6D local pose PPO training & TorchScript export
│   ├── train.py / evaluate.py  # Position-only XYZ PPO training, parallel rollout & eval
│   ├── sim_xyz.py / sim_pose.py    # Interactive XYZ sim & calibrated loaded-pose benchmark
│   ├── compare.py / live_compare.py # Pinocchio IK vs PolicyIK offline/live comparison
│   └── hardware_shadow.py / sdk_shadow_plant.py # Read-only preflight & MuJoCo shadow plant
├── models/                     # RS / DM URDFs, collision meshes & bundled PPO weights
│   ├── rs/                     # B601-RS models & weights (*_pose.pt, *_ppo.zip, etc.)
│   ├── dm/                     # B601-DM models & weights (*_pose.pt, *_ppo.zip, etc.)
│   └── THIRD_PARTY_MODELS.md   # Model provenance and licenses
├── docs/                       # Bilingual dev notes, benchmark CSV & demo GIFs
│   ├── development-notes.md    # Chinese development notes, roadmap & measurements
│   ├── development-notes.en.md # English development notes, roadmap & measurements
│   ├── pinocchio-comparison.csv # 12 simulation comparisons for the Pinocchio migration
│   ├── pose-comparison.csv     # 24-run offline pose-control benchmark table
│   └── assets/                 # Simulation and evaluation GIFs used in README
├── tests/                      # Offline unit & regression test suite (SDK + simulation)
├── tools/                      # Offline MJCF collision builders & optional end-effector IMU diagnostics
│   ├── build_dm_model.py       # Build separate DM simulation and planning scenes from URDF and meshes
│   ├── sync_rs_scene.py        # Sync the RS gripper, joints and visuals, then rebuild SDK collision geometry
│   ├── build_sdk_collision.py  # Build standalone RS SDK collision MJCF with gripper sweep
│   └── imu_vibration_diag.py   # Optional end-effector IMU (H30MINI/N300PRO) modal calibration, audit & A/B plot tool
├── compare-ik.sh               # Launcher for live Pinocchio vs PolicyIK comparison
└── pyproject.toml              # Training & simulation environment dependencies (uv)
```

[Development notes and experiment results](docs/development-notes.en.md) · [Model provenance](models/THIRD_PARTY_MODELS.md)
