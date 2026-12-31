# Rebot-PolicyIK development notes

[Project README](../README.en.md) · [简体中文](development-notes.md)

**Versions**　Training and simulation 0.1.0 · Hardware SDK 0.6.0

Operator commands display Chinese and English together. Use `--verbose` in example 10 for joint diagnostics. The position-only example and evaluation use `--details`. Preflight prints a verdict and report path. Add `--json` for a machine-readable summary on stdout. The CLI summarizes unhandled exceptions in one line. For development, set `POLICYIK_DEBUG=1` to see the traceback for such an exception. These commands only print the version.

```bash
.venv/bin/python -m rebot_policyik.train --version
.venv-hardware/bin/python examples/10_policyIK_pose.py --version
```

Train a separate PPO policy for each reBot B601 arm in MuJoCo. On hardware, RRT-Connect plans a six-joint path and PolicyIK refines the endpoint using encoder feedback. Position training uses absolute XYZ in the base frame. Pose refinement tracks position and orientation together. RS controls `gripper_end` and DM controls `end_link`.

## Pose control comparison

The baseline is [`aa62f78`](https://github.com/LAN-GER/Rebot-PolicyIK/commit/aa62f7800246a9d018f163f44fd20c6b80adb687). In example 10 the previous controller finished the path before deciding whether to refine the pose. Even small corrections could restart a zero velocity command. The current controller can correct persistent tracking error during deceleration.

| Component | Previous revision | Current default |
| --- | --- | --- |
| Pose correction | Six-dimensional damped least squares (DLS) determined the joint increment | An arm-specific 6D PPO actor determines the increment |
| Handoff | Checked after path completion | Eligible during the last 400 ms. Pending corrections continue across the boundary. |
| Command interpolation | Linear over each 30 Hz interval | Overlapping 100 ms quintics with continuous position, velocity and acceleration |
| Feedback and decisions | Feedback dropped to 30 Hz during refinement | 100 Hz feedback throughout pose motion, 30 Hz decisions |
| Example 10 fine speed cap | 15°/s | 5°/s. Path and homing caps remain 40°/s and 45°/s. |
| Simulation | Original plant inertia with identified feedforward in the controller | Plant also uses identified masses, centers of mass, inertias and joint dynamics |
| Example 10 arrival | Status and pose, joint diagnostics with `--details` | Hold confirmation by default, one line with `--details`, full diagnostics with `--verbose` |

Planning still uses numerical IK and RRT-Connect. Joint limits, collision checks and settling checks remain active. Examples 11 and 12 use pose control for the center move. Their subsequent splines and homing do not use blending. Free-orientation XYZ uses a separate position policy.

### Matched simulation on identified dynamics

Each arm started at home and kept its initial orientation while moving to `0.3 0.3 0.3` m in the base frame. The path cap was 40°/s, with 1 mm and 1° tolerances and a 200 ms settling window. The simulated tool carried an extra 0, 50, 100 or 150 g unknown to the controller. Each combination ran once. [All 24 runs](pose-comparison.csv)

The previous SDK ran against the current plant with its original refinement settings. The two current modes, `staged_ppo` and `blended_ppo`, differ only in `pose_blend`. Compare these two rows to isolate the effect of blending. Example 10 with `--no-pose-blend` still uses 6D PPO and quintic interpolation.

| Arm / load | Controller | Arrival (s) | Position / rotation error (mm / °) | Restarts | Peak velocity command step (°/s) | Peak feedforward step (N·m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RS / 100 g | Previous DLS | 4.448 | 0.857 / 0.156 | 2 | 0.635 | 0.067 |
| RS / 100 g | Staged PPO | 4.660 | 0.452 / 0.086 | 1 | 0.044 | 0.025 |
| RS / 100 g | Blended PPO | 4.532 | 0.602 / 0.114 | 0 | 0.019 | 0.017 |
| DM / 150 g | Previous DLS | 4.550 | 0.969 / 0.192 | 2 | 0.586 | 0.369 |
| DM / 150 g | Staged PPO | 5.240 | 0.628 / 0.147 | 1 | 0.018 | 0.011 |
| DM / 150 g | Blended PPO | 5.240 | 0.628 / 0.147 | 1 | 0.018 | 0.011 |

From nominal path completion through settling, a restart counts a transition from all six commanded velocities at zero to any nonzero velocity command. Peak steps are the largest absolute changes between consecutive sends across all axes in that same window. These command metrics cannot establish a physical stop or measure vibration amplitude.

- **RS** blended 10 corrections at both 100 and 150 g, with zero restarts. At 100 g blending saved 128 ms over staged PPO and increased position error by 0.15 mm within tolerance. Arrival took 84 ms longer than the previous revision.
- **DM** applied no early corrections at 150 g. Both current modes gave the same result. Command steps decreased, arrival took 690 ms longer than the previous revision and one restart remained.
- **Other loads** gave matching arrival results across all three controllers with zero restarts. Simulation used fixed cycles and ideal feedback. [Reproduce both current modes and review limitations](#identified-mujoco-simulation)

### RS hardware observation

Example 10 moved to `0.3 0.4 0.4` m while keeping the initial orientation. The run took 6.81 s with errors of 0.30 mm and 0.02° from encoder forward kinematics. The log recorded 48 PPO evaluations and 11 corrections applied during the path. The first correction began with 339 ms of nominal motion remaining. This confirms early blending on hardware. The target differed from the simulation, and no matched baseline hardware run was available to quantify a change in vibration.

## Select RS or DM

Training, interactive simulation, IK comparison, encoder preflight and hardware example 10 share the arm selector. The default is RS. To use DM, edit `hardware_yaml` and restart the command. [Arm selector](../config/rebotarm.yaml)

```yaml
hardware_yaml: rebotarm_dm.yaml
```

Each arm has its own URDF, MuJoCo model, PPO checkpoint and inference actor. Each arm’s `meshes/` directory contains the official STL files. DM embeds its planning hulls in `dm_arm.xml`. [RS assets](../models/rs/) · [DM assets](../models/dm/)

Run `./compare-ik.sh --config rebotarm_dm.yaml --interactive` for a live DM comparison.

Switch back with `hardware_yaml: rebotarm_rs.yaml`. Use `--config rebotarm_dm.yaml` or `--config rebotarm_rs.yaml` to override one run. Each profile selects its coordinate system, joint limits, tool frame, collision geometry and weights. RS uses SocketCAN. DM uses a serial bridge at 921600 baud, by default on `/dev/ttyACM0`. Both RS and DM use MIT mode with calibrated dynamics feedforward. The application controls the gripper separately. [DM device profile](../config/rebotarm_dm.yaml)

Start the interactive simulator from the repository root.

```bash
.venv/bin/python -m rebot_policyik.sim_xyz
```

The DM viewer shows convex pieces derived from the original collision meshes. Finger geometry covers the full gripper stroke.

## 6D pose refinement

`move_to_pose` uses `b601_<arm>_pose.pt` as needed during final deceleration or after the path ends. Example 10 keeps the measured orientation for XYZ input. The base-frame residual combines translation with the shortest rotation vector scaled by 0.1 m/rad. Singular value decomposition of the Jacobian provides orthogonal motion axes. The 60 inputs are six singular values, six error components, 36 joint basis coefficients, six velocities and the six previously accepted increments. The actor learns a response along each direction and outputs six joint increments. Planning retains numerical IK. During refinement, the controller checks the policy proposal against speed, joint, local workspace and collision limits before sending it. Arrival checks remain active.

```bash
.venv/bin/python -m rebot_policyik.train_pose --arm dm --out runs/pose-dm
.venv/bin/python -m rebot_policyik.train_pose --arm rs --out runs/pose-rs
.venv/bin/python -m rebot_policyik.train_pose --arm dm --resume models/dm/b601_dm_pose_ppo.pth --updates 20 --out runs/pose-dm-next
```

Training starts from collision-free forward kinematics pairs sampled in MuJoCo. PPO uses a local linear approximation with randomized tracking delay, response and low-speed friction. Each update collects 32 steps across 128 environments. The reward balances pose error, lateral deviation, speed and first and second action differences. Outputs include `pose_ppo.pth`, a TorchScript actor and `metrics.json`. The score counts 1024 sampled tasks that meet both 1 mm and 1° at step 48. This local evaluation omits full contact dynamics and does not measure hardware success.

The animation shows 48 steps of local evaluation with the bundled checkpoints and a response time of 0.30 s for both arms. Each dot represents one task, with position error on the horizontal axis and orientation error on the vertical axis. White dots meet both limits of 1 mm and 1°. The count appears above each plot.

![At step 48 of local 6D evaluation, RS meets both limits in 977 of 1024 tasks and DM in 972](assets/eval-pose.gif)

Load a custom actor with `PolicyIK(config_path="rebotarm_dm.yaml", pose_actor_path="runs/pose-dm/b601_dm_pose.pt")`. The SDK checks the arm and model format before connecting. Use `--verbose` in example 10 for the count and policy type. `diagnostics["refinement_policy"]` is `pose_ppo` or `xyz_ppo` when used and absent on direct arrival.

## Position training

To **resume training** with four arms in one window, choose the command for your arm and a fresh output directory. The trainer checks the checkpoint against the selected arm before training.

```bash
# DM
.venv/bin/python -m rebot_policyik.train --config rebotarm_dm.yaml --resume models/dm/b601_dm_ppo.zip --envs 4 --parallel --render --steps 16384 --out runs/dm-next
# RS
.venv/bin/python -m rebot_policyik.train --config rebotarm_rs.yaml --resume models/rs/b601_rs_ppo.zip --envs 4 --parallel --render --steps 16384 --out runs/rs-next
```

For a new policy, omit `--resume`. First train PPO to approach targets, then resume with `--servo-feedback` to calibrate and train the local refinement layer. A feedback run saves `policy.zip` and `b601_rs.pt` or `b601_dm.pt`. Use `PolicyIK(actor_path=..., config_path=...)` to load your own compatible actor in the SDK.

Evaluate the bundled DM policy with `.venv/bin/python -m rebot_policyik.evaluate --config rebotarm_dm.yaml --episodes 32 --tolerance .001`. For RS, select its profile. The DM checkpoint contains 278,528 training steps. With seeds 10000–10031 from their respective nominal starts, both policies held the last 30 samples within 1 mm in 32/32 simulated episodes with zero contacts.

To reproduce DM training, run `python -m rebot_policyik.train --config rebotarm_dm.yaml` in the simulation environment. First add `--envs 4 --steps 262144 --out runs/dm-approach`. Then run again with `--resume runs/dm-approach/policy.zip --servo-feedback --envs 4 --steps 16384 --out runs/dm-fine`.

Both physical arms use the same pose example.

```bash
.venv-hardware/bin/python examples/10_policyIK_pose.py
```

**Parking from pose control.** The controller checks the parking pose and path. DM targets `[0, -1, -1, 0, 0, 0]°` within ±5° per joint and requires 0.2 s at low speed. RS targets six zeros and requires fresh feedback from all six joints within ±1° after the zero commands are sent. [RS profile](../config/rebotarm_rs.yaml) · [DM profile](../config/rebotarm_dm.yaml)

The read-only DM preflight samples the real encoders, rehearses a 5 mm lift on simulated motors and records the selected arm in the report.

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow --config rebotarm_dm.yaml --output "runs/dm-shadow-$(date +%Y%m%d-%H%M%S).json"
```

## Quick start

Already using the six-axis Seeed example? See [Migrating Seeed example 7](#migrating-seeed-example-7).

Install uv on Linux x86-64 and create the Python 3.12 environment from the repository root. The checkout includes both pretrained policies.

```bash
git clone https://github.com/LAN-GER/Rebot-PolicyIK.git
cd Rebot-PolicyIK
uv sync --frozen --python 3.12
uv run --frozen python -m rebot_policyik.sim_xyz
```

- [Watch four arms train in one window](#watch-training).
- [Compare both controllers live](#live-comparison).
- [Install the SDK](#hardware-sdk) and [enter poses on hardware](#interactive-hardware-poses).

### Hardware session behavior

Example 10 accepts three or six numbers. Three retain the measured orientation. Six set an explicit orientation. For a position target with free orientation, use `examples/policyik_xyz.py`. The requested orientation affects reachability.

- **Rejected goal.** The terminal gives the reason. The controller maintains the previous hold and accepts another goal.
- **Interrupted or timed-out move.** The controller cancels the goal and holds a verified position. Enter the next target there.
- **Exit.** Enter `q` to plan a return to the configured parking pose `home_deg`. The drives disable after all axes settle within the profile's tolerance.
- **Feedback freshness.** Each encoder sequence keeps the timestamp of its first sample. The age limit is about 66.7 ms on RS and 133.3 ms on DM. Expired feedback triggers fault protection.
- **Drive or communication fault.** If a hold cannot be verified or maintained, the controller reports the fault and attempts to disable the drives.

## Enter XYZ in simulation

Run in a graphical desktop terminal. A green marker indicates the goal and a red marker the tool center. OMPL 2.0.1 plans from the measured six-axis posture and PolicyIK refines the final position.

```bash
.venv/bin/python -m rebot_policyik.sim_xyz
```

Enter absolute base-frame XYZ in metres, for example `0.48 -0.04 0.38`, followed by `0.46 0.03 0.36` after arrival. Simulation continues holding between inputs. Enter `q` to park the selected model and close the window.

The replay shows RS and DM side by side. After the first goal, both arms move to `0.32 0.30 0.56` and then `0.38 -0.28 0.24` before parking. In the GIF, a red dot marks the goal and a white line traces the tool path.

![RS and DM reaching three XYZ goals in MuJoCo and returning to park](assets/sim-xyz.gif)

Candidate endpoints come from the MuJoCo TCP Jacobian and are ranked by joint travel and limit margin. RRT-Connect searches joint space and shortcuts valid segments. Edges use at most 0.5° joint-space spacing and 0.75 mm search padding per collision geometry. Only the RS Link2–Link5 pair uses a 0.5 mm clearance threshold. Checks respect MJCF collision filters and exclusions. Physical obstacles must be modelled to participate. [OMPL state and motion validation](https://ompl.kavrakilab.org/stateValidation.html)

In simulation the path normally hands over near 3 mm from the goal. A separate dynamics state previews each command for a control cycle and checks each physics substep for contact and limits. A stalled or drifting refinement can trigger one closer approach. The arm holds after arrival or rejection. Returning home also uses the planner. On hardware the SDK checks each joint reference against current encoder feedback.

In the RS workspace, `0 0 0.3` is rejected. Try `0.20 0 0.30` at the same height. To see a detour, enter `-0.169 -0.311 0.072` followed by `-0.258 0.106 0.046` in the comparison window. [Recorded detour](../runs/rrt-connect/detour.json)

## Migrating Seeed example 7

1. Activate the Python environment used by your existing application. Install this SDK once, substituting your checkout path. Skip this step if the environment already has the current SDK.

   ```bash
   python -m pip install -e /home/lan/code/rebot-PolicyIK/rebot_policyik_sdk
   ```

2. In the existing six-axis IK code, change the two import prefixes below. Apply the same prefix change to `joint_to_pose` if you use it.

   ```diff
   -from reBotArm_control_py.actuator import RebotArm
   -from reBotArm_control_py.controllers import RebotArmEndPose
   +from rebot_policyik_sdk.actuator import RebotArm
   +from rebot_policyik_sdk.controllers import RebotArmEndPose
   ```

Run your application's usual launch command. Existing calls to `ctrl.start()`, `ctrl.move_to_ik(...)` and `ctrl.end()` use the new planner and refinement controller. [PolicyIK pose example 10](../examples/10_policyIK_pose.py)

`RebotArmEndPose.move_to_ik(x, y, z, roll=0, pitch=0, yaw=0)` accepts a base-frame pose. The interactive script explicitly supplies the current RPY when only XYZ is entered. A successful move returns `True`. A recoverable rejection or timeout returns `False` with a reason in `ctrl.last_error`. Drive faults and blocked homing raise exceptions. If `HomeHoldingError` is raised, the arm is still holding. Clear the return path and retry `ctrl.end()`. The included examples handle this prompt. `PolicyIK.move_to_ik(x,y,z)` allows free orientation.

Compatibility covers example 7’s six-axis pose interface with MIT mode on both RS and DM. The gripper is separate (`arm.has_gripper == False`). Example 8 trajectories and other drive modes have separate APIs. Joint position, velocity and torque are reported in rad, rad/s and N·m. Missing torque values are NaN. [Upstream example 7](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/example/7_arm_ik_control.py)

## Hardware SDK

The SDK ships separate position and pose PPO actors for each arm. The public position target is absolute XYZ in metres. The controller plans from measured joints, then updates local refinement at about 30 Hz. The device profile sets the command rate, gains and transport. Pinocchio supplies forward kinematics and gravity feedforward for MIT.

Motion and homing check the full joint path, measured pose, previous and proposed references, and a one-cycle velocity projection. The collision model includes the base, links, floor and empty gripper swept over its stroke. RS Link2 and Link5 use 110 and 25 convex parts respectively. The planner and servo use `rs_link2_link5_margin` (0.5 mm) only between these two bodies. Keep workspace fixtures, payloads and added tools clear of the planned motion. Endpoint accuracy is estimated from encoders.

Install the SDK from the repository root in a Python 3.10 environment. MotorBridge supplies SocketCAN transport for RS and serial transport for DM. The package includes both device profiles and runtime models.

```bash
python3.10 -m venv .venv-hardware
.venv-hardware/bin/python -m pip install -e ./rebot_policyik_sdk
```

In the base hardware profiles, `channel` selects the SocketCAN interface or DM serial device, `rate` sets the MIT command rate (250 Hz on RS, 200 Hz on DM), and `joints` lists motor IDs, models and MIT gains in J1–J6 order. Path and refinement feedback run at 100 Hz. The controller blends 30 Hz corrections using overlapping quintic ramps at the send rate. Examples 9–14, the position-only example, and hardware preflight accept `--config`. In Python, use `PolicyIK(config_path=...)`. Relative paths resolve from the YAML file that declares them. [RS profile](../config/rebotarm_rs.yaml) · [DM profile](../config/rebotarm_dm.yaml)

```python
from rebot_policyik_sdk import MotionRejected, PolicyIK

# Run with the arm supported and exclusive control of the six axes.
with PolicyIK() as arm:
    x, y, z = arm.get_position()
    for dz in (0.005, 0.0):
        try:
            reached = arm.move_to_ik(x, y, z + dz, timeout=15)
        except MotionRejected as exc:
            print(f"Goal rejected, holding · {exc}")
            continue
        print("Reached" if reached else "Timed out, holding", arm.get_position())
# Normal context exit requests homing and disable.
```

- `start()` reads the measured joints and seeds a holding reference. Default RS negative zero-feedback allowances are 0.2° for J2 and 2° for J3. A reading just below zero within that allowance seeds a 0° command. FK and gravity still use raw feedback. Commands respect model limits.
- Startup reads all six encoders and validates the hold path before switching to MIT mode and enabling the drives in sequence. After each enable acknowledgement it refreshes all six positions, checks the hold reference and sends holds to the enabled axes. RS reads position registers in parallel and DM requests fresh state frames. `start()` returns after fresh feedback arrives from all six axes after takeover.
- `move_to_ik(x, y, z, *, tolerance=0.001, timeout=15.0)` blocks for solving, planning and execution. It returns `True` after stable arrival, or `False` on timeout while holding. A recoverable motion failure raises `MotionRejected`. Planning runs in the caller while the servo loop continues holding.
- `get_position()` returns XYZ from the latest valid feedback.
- In pose control, `end()` follows a collision-checked RRT-Connect path to `home_deg`. Each segment uses a quintic curve with speed and acceleration limits. `PolicyIK` sets the homing speed independently through `max_home_speed`, which defaults to 0.05 rad/s. RS caps this speed at 45°/s. It waits up to 0.5 s after writing all six zero commands for new readings from every joint. Each error must be within the tighter of 1° and `home_tolerance_deg`, with each speed at or below 0.05 rad/s. DM waits up to 3 s and requires all axes to stay within the configured tolerance and at or below 0.05 rad/s for 0.2 s.
- An application exception leaving an active context can raise `PositionHoldingError` while the servo loop continues holding. Catch it outside the context and keep the controller available. Blocked homing can raise `HomeHoldingError`. Retry `end()` after clearing the path, or support the arm before explicitly calling `end(home=False)`. In the supplied examples Ctrl+C requests home. When a hold becomes impossible the software attempts to disable the drives.
- `PolicyIK(actor_path=..., max_joint_speed=...)` accepts a compatible actor and a speed limit. The direct SDK defaults to its bundled actor and 0.05 rad/s per joint.

Start the [position-only example](../examples/policyik_xyz.py) to inspect the current TCP and enter consecutive goals.

```bash
.venv-hardware/bin/python examples/policyik_xyz.py
```

Enter three absolute base-frame coordinates per line. A timeout or rejection reports the reason and holds the arm. Use `--details` to see joint diagnostics or pass `diagnostics=report` to the SDK method for structured data. Supply three initial coordinates on the command line or use `--up-5mm` for a first lift along base +Z. Both continue to the interactive prompt.

Enter `q` once the path is clear and the parking pose is supported. Ctrl+D also requests home. A blank line keeps waiting.

### DM folded startup and clearance diagnostics

The [DM profile](../config/rebotarm_dm.yaml) sets `j2_positive_zero_tolerance_deg: 2.0` and `j3_positive_zero_tolerance_deg: 3.0` for positive encoder feedback near the upper stops. Both joints retain a 0° position command ceiling. Preflight records tolerated readings in `tolerated_zero_readings`.

When J3 starts in `[-3°, +3°]`, DM pose control first checks the hold target at `min(measured J3, -1°)`. If blocked, it tests up to 2° farther in the negative direction in 0.5° increments in the model, with a maximum total lift of 4° from the measured angle. Before enabling the drives, the controller verifies the full lift path. Only existing contacts between `link2` and `link4` or between `link2` and `link5` can be released. Checks resume for each pair as soon as it separates. Each collision geometry has a 0.75 mm margin, so even a positive gap can trigger a check if it is below 1.5 mm.

After all drives are enabled, J3 must stay at or below `-0.5°` and the hold path must pass full collision checks for 100 ms before normal control starts. If this takes more than 2 s, startup aborts and the controller attempts to disable the drives. [DM takeover code](../rebot_policyik_sdk/controller.py)

The [parked-pose regression test](../tests/test_sdk_dm.py) replays a recorded pose with J3 at −1.016° and J4 at +2.328°. The initial `link2 ↔ link5` gap is 1.130 mm. Moving J3 back to −1° would reduce the gap to 1.081 mm. The controller selects −1.516° and checks the sweep before takeover. A positive gap below the margin indicates insufficient clearance. A zero or negative gap indicates contact or overlap in the model.

Both commands below run without connecting to the arm. The first tests folded startup with simulated motors. The second checks the example 12 trajectory from a predefined pose without reading the current encoder positions.

```bash
.venv-hardware/bin/python -m unittest discover -s tests -p test_sdk_dm.py -k folded -v
.venv-hardware/bin/python examples/12_tcp_point_orbit.py --config rebotarm_dm.yaml --check-only
```

### Dynamics profiles and gains

The calibrated RS and DM URDFs ([RS URDF](../config/rs_calibration/ReBot_Arm_RS_identified.urdf) / [DM URDF](../config/dm_calibration/reBot-DevArm_identified.urdf)) are exported from the upstream dynamics identification pipeline [Parameter-Identification](https://github.com/hopcan/Parameter-Identification). Example 13 writes machine-specific cogging coefficients directly into `<torque_ripple>` tags inside the active URDF. The first write creates a local `.bak` copy (ignored by Git). The hardware measurements below describe the calibration used for each recorded run.

- **RS.** [rebotarm_rs.yaml](../config/rebotarm_rs.yaml) loads one identified URDF from `calibration_dir: rs_calibration` (supplying identified mass properties, `<dynamics friction>`, and `<torque_ripple>` terms), along with tuned MIT gains and `friction_scale`, `ki_scale`, and `ripple_scale`. Example 10 selects this profile by default via `config/rebotarm.yaml`; `--check-only` prints the resolved file and mode and exits offline. [RS profile](../config/rebotarm_rs.yaml) · [Identified URDF](../config/rs_calibration/ReBot_Arm_RS_identified.urdf) · [Calibration workflow](../README.en.md#dynamics-profiles-and-calibration-files)
- **DM.** The profile uses `arm_control_mode: mit` and `rate: 200` and loads one identified URDF from `calibration_dir: dm_calibration`. The URDF supplies the identified mass properties, `<dynamics friction>` and `<torque_ripple>` terms. Startup sets MIT mode before enabling the drives. Gravity, velocity, friction and ripple feedforward and host-side damping are applied according to the control stage. [DM profile](../config/rebotarm_dm.yaml) · [Identified URDF](../config/dm_calibration/reBot-DevArm_identified.urdf)
- **Gains.** Both RS and DM MIT gains live directly in `joints` inside their respective profiles (custom wrapper selectors can still override them with `tracking_gains.kp/kd`). Example 9 reads compliance gains from `gravity_compensation`.

The bundled RS profile uses `friction_scale: [0.50, 0.60, 0.85, 0.90, 0.45, 0.40]`, `ki_scale: 0.2`, `ripple_scale: [[0.75, 0.60], 0.70, 0.75, [1.00, 0.65], [1.00, 0.30], [0.60, 0.95]]`, and `ripple_lead_s: [0.0040, 0.0020, 0.0050, 0.0040, 0.0045, 0.0045]`. With the current calibration, `rs_tracking: auto` resolves to `full_dynamic_ripple`. DM uses `friction_scale: [0.90, 0.60, 0.90, 0.50, 0.65, 0.75]` in J1–J6 order and `ripple_scale: 1.0`. [RS profile](../config/rebotarm_rs.yaml) · [DM profile](../config/rebotarm_dm.yaml)

Both arms share [dynamics.py](../rebot_policyik_sdk/dynamics.py). Hand guiding uses `pin.computeGeneralizedGravity` at the measured joint angles. Smooth tracking uses one call to `pin.rnea` at the reference angles, velocities and accelerations. When gravity is evaluated at measured angles, the controller uses `g(q_meas) + (RNEA(q_ref, v_ref, a_ref) - g(q_ref))` to retain the reference inertia and velocity terms. The SDK applies friction, cogging and integral corrections separately.

For RS, `rs_tracking: auto` inspects `<torque_ripple>` tags in the identified URDF: it selects `full_dynamic` (Pinocchio RNEA + URDF friction FF + outer integral) for a physical-only URDF and `full_dynamic_ripple` when `<torque_ripple>` harmonic entries are present (supporting multiple `<harmonic order="..." cos_nm="..." sin_nm="..."/>` terms per joint). Motor offsets and ripple coefficients belong to the calibrated physical unit and encoder zeros, and can be measured on-robot with [13_ripple_calibrate.py](../examples/13_ripple_calibrate.py) directly into the URDF. The profile also exposes `friction_scale` (scalar or 6-axis list), `ki_scale`, and `ripple_scale` (scalar or 6-axis list); set `rs_tracking: full_dynamic` or `ripple_scale: 0.0` to use physical parameters alone. Profile loading fails if `calibration_dir` is omitted, missing a URDF, or contains more than one URDF.

RS tracking runs in a **250 Hz fixed-phase, send-first MIT loop** (with 100 Hz path feedback): gravity, inertia, and friction feedforward use the smooth trajectory reference (`q_ref`, `v_ref`, `a_ref`), while **high-order cogging ripple is phase-locked to the per-axis time-extrapolated physical rotor angle `q_rotor = q_meas + v_ref * clip(now - axis_stamps, 0, 0.02)`**. Its bounded outer integral updates with feedback using a deadband, low-speed gating, and fast reversal bleed. DM runs a **200 Hz fixed-phase, send-first MIT loop** (phase-locked 2:1 to 100 Hz path feedback) with calibrated RNEA torques, per-axis `tanh(v / 0.04)` Stribeck friction feedforward, `<torque_ripple>` cogging feedforward, spline velocity feedforward, host-side extra viscous damping for `kd > 5.0`, and a bounded deadbanded integral (`DM_KI`). [DM profile](../config/rebotarm_dm.yaml) · [DM calibration directory](../config/dm_calibration/)

### Interactive hardware poses

Run the PolicyIK pose example from the repository root. The selector defaults to RS. Pass `--config rebotarm_dm.yaml` to select DM for one run. Add `--check-only` to load the model, policy and calibration offline and print the resolved mode and send rate.

```bash
.venv-hardware/bin/python examples/10_policyIK_pose.py
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml --check-only
```

A single 0.04 rad tracking discrepancy during motion limits reference advance. Sequential enable still checks the take-over posture.

The last waypoint is normally one quarter of the requested position tolerance from the goal, capped at 0.3 mm. Staged refinement waits for the path to finish with joint deviations within 2° and the low-speed condition satisfied. RS and DM pose moves can start corrections during deceleration.

Handoff uses position-difference encoder velocity, limited to 4°/s. Once the final reference has been sent or refinement has started, default arrival requires position within 1 mm, orientation within 1° for pose commands and tracking deviations within 2°. Feedback must remain fresh with no more than 0.10° encoder spread on each joint for 0.20 s.

A failed pose shows the reason, stage, elapsed time and encoder-estimated error. Example 10 confirms arrival in one line. Use `end_state` to see the current pose. Add `--details` for elapsed time, pose errors and PPO counts on the same line, or `--verbose` for full diagnostics.

During planned motion and parking, each MIT send recomputes the quintic reference and checks limits and collisions using the latest valid feedback. RS and DM send at 250 Hz and 200 Hz respectively by default. Feedback runs at 100 Hz during path tracking, refinement and parking. Local corrections run at 30 Hz. A delayed send or encoder lag slows reference progress.

`PolicyIK.start()` runs a ref-counted `gc.collect(); gc.freeze()` before entering the servo loop and unfreezes on shutdown (`_finish()` / `atexit`), preventing 50–180 ms Gen-2 Python GC pauses from stalling CAN feedback deadlines.

#### Identified MuJoCo simulation

Run these commands from the checkout in a separate process without connecting any motors. Each run compares staged and blended control from configured home at the initial orientation. The default XYZ target is `0.3 0.3 0.3` metres.

```bash
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --xyz 0.3 0.3 0.3
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --payload-kg 0.1
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml --payload-kg 0.1
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml
```

Each arm carries a simulated 100 g load and moves to `0.3 0.3 0.3` while holding its initial orientation. The left controller waits until the path ends to refine the pose. The right can start during deceleration. In this run, both DM controllers reached the goal in 3.35 s without refinement.

![Staged and blended pose control on RS and DM with a simulated load](assets/sim-pose.gif)

`sim_pose` and `sdk_shadow_plant.Plant` with a hardware profile share a MuJoCo plant. It retains the MJCF collision shapes and actuator torque limits and imports masses, centres of mass, inertia tensors, joint friction, damping and cogging harmonics from the single identified URDF in `calibration_dir`. The fixed RS gripper contributes its mass once. Loads use simulated joint angles and velocities independently of controller feedforward scales. Physics steps are at most 1 ms. Training and the SDK path collision model are unchanged.

`--payload-kg` adds the inertia of a 20 mm radius sphere at the TCP without controller compensation or extra collision geometry. Each JSON line reports arrival time from motion start, pose errors, peak simulated speed, and peak per-send changes in velocity and torque feedforward after the path ends. `reference_restarts` counts transitions from all-zero commanded velocities to a moving reference after the path. This fixed-rate test uses ideal feedback and does not reproduce bus jitter, encoder quantization, backlash or thermal drift.

#### Pinocchio feedforward validation

The baseline was [`0d6402e`](https://github.com/LAN-GER/Rebot-PolicyIK/commit/0d6402e592d55881baca26aa227691b9e505582d). Both implementations used the same calibrated URDFs and bundled PPO weights. All checks ran offline with Pinocchio 3.9.0 and MuJoCo 3.8.1.

**Torque comparison**　Using seed `91000`, we sampled 1,000 joint states per arm and checked gravity, reference trajectory and mixed-state torques. The largest absolute differences across all six joints were `1.11 × 10⁻¹⁶ N·m` for RS and `2.22 × 10⁻¹⁶ N·m` for DM.

**Closed-loop simulation**　Each arm moved from park to `0.3 0.3 0.3` m while holding its initial orientation. The table shows the larger arrival error across the staged and blended modes for each load. Arrival times, errors, restart counts and all other metrics matched at the precision reported by the simulator in all 12 cases. [Before and after data (CSV)](pinocchio-comparison.csv)

| Arm | Load (g) | Staged (s) | Blended (s) | Max position error (mm) | Max orientation error (°) |
| --- | ---: | ---: | ---: | ---: | ---: |
| RS | 0 | 3.780 | 3.712 | 0.2363 | 0.0290 |
| RS | 100 | 3.920 | 3.772 | 0.2171 | 0.0420 |
| RS | 150 | 3.992 | 3.880 | 0.2632 | 0.0465 |
| DM | 0 | 3.350 | 3.350 | 0.2279 | 0.0652 |
| DM | 100 | 3.350 | 3.350 | 0.9438 | 0.1680 |
| DM | 250 | 3.870 | 3.780 | 0.7304 | 0.1908 |

To rerun the current implementation, run these commands from the repository root. Each load produces two JSON records, staged first and blended second.

```bash
for kg in 0 0.10 0.15; do
  .venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --payload-kg "$kg"
done
for kg in 0 0.10 0.25; do
  .venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml --payload-kg "$kg"
done
```

#### Blending RS and DM pose corrections

Example 10 holds the measured orientation even for XYZ input. On RS and DM, `move_to_pose` enables blending by default during the last 400 ms of final deceleration. Measured and nominal poses must be within 6 mm of the goal, with rotation weighted at 0.1 m/rad. The path must be unpaced, measured and planned speeds at most 4°/s per axis, and joint deviations within 2° of both the current command and final waypoint. Position or rotation tracking error must exceed the entry threshold for at least one 30 Hz interval. The threshold starts at 1.5 times the tolerance and drops to 1.15 times in the final 250 ms at peak joint speeds up to 2°/s. In the final 100 ms at up to 1°/s, the threshold equals the tolerance. No blend starts inside goal tolerance.

The moving target is the uncorrected path pose adjusted for the small gap between its endpoint and the requested pose. The 6D policy corrects the measured residual to that moving target. A quintic weight increases from 6 mm to 1 mm with a rate limit and a 250 ms ramp. Both arms use a 0.6 s response time while the path is still in progress. The controller adds position, velocity and acceleration, reserving the remaining path speed and acceleration before accepting increments. Each combined send passes lead, local region, limit, collision and coast checks. Pending ramps, policy history and the inference clock continue across the path endpoint without a fixed wait.

If blending did not start during the path and refinement is still needed, both arms use a 150 ms ramp and a 300 ms response time. Parking and continuous splines are unchanged. Disable early blending with `--no-pose-blend` in example 10 or `PolicyIK(..., pose_blend=False)`.

In example 10 use `--verbose` to see accepted in-path increments (`blend_updates`) and nominal travel remaining at the first increment (`blend_lead_ms`). Total `policy_evaluations` includes in-path inference. Trace phase `blend` marks simultaneous tracking and refinement.

Each correction adds a 100 ms quintic displacement with zero velocity and acceleration at both ends. The controller bounds their combined per-joint acceleration at 30°/s². It checks the combined target and each outgoing step. Once refinement is active, corrections stop when both measured errors fall within 70% of their respective tolerances or stay within the original tolerances for 200 ms. Pending ramps finish before the usual 200 ms stationary check begins. Fluctuations between 70% and 100% of tolerance do not restart corrections. A path that reaches the goal directly skips refinement.

When refinement runs, `diagnostics["fine_handoff"]` contains up to 0.5 s of sends on each side of the first refinement send, within the move. Each row includes relative time, joint references and measurements, reference velocity, commanded torque and separate friction and extra damping terms when available on DM. For point-to-point motions that skip refinement, `diagnostics["path_tail"]` retains the last 0.5 s relative to the final send. In example 10, `--verbose` reports peak changes in velocity and torque commands, the joint and phase of the largest torque step, and the maximum send gap in this window.

Since SDK 0.4.12 path advancement responds to encoder lag each feedback cycle. Refinement bounds estimated translation and rotation to limit reference accumulation. Detailed output includes limited-cycle counts and the maximum send gap.

Example 10 defaults to per-joint caps of **40°/s** on the path, **5°/s** in refinement and **45°/s** on return to park. `--max-joint-speed-deg-s 5` caps path and refinement at 5°/s. Parking uses its independent 45°/s cap. The equivalent SDK settings are `PolicyIK(max_joint_speed=math.radians(40), max_fine_speed=math.radians(5), max_home_speed=math.radians(45))`.

Type `x y z [roll pitch yaw]` in metres and radians (XYZ alone keeps the current RPY), or prefix with `lin` (`lin x y z [roll pitch yaw]`) for a collision-checked Cartesian straight-line move (`arm.move_linear_pose(...)` / `ctrl.move_linear_pose(...)`). Use `state` for joint angles and `end_state` for the selected tool pose. Copying the current pose provides an initial target. Each completed goal transitions to hold.

`arm.move_to_pose(x, y, z, roll=0., pitch=0., yaw=0., timeout=15.)` and `arm.move_linear_pose(x, y, z, roll=None, pitch=None, yaw=None, *, speed=None, step_m=0.005, step_rad=2°, tolerance=0.001, timeout=15., refine=True)` cover joint-space and Cartesian straight-line pose control. Point-to-point planning checks a collision-free direct edge first, falls back to RRT-Connect when obstructed, smooths multi-segment detours with a collision-verified C2 spline, and refines the endpoint with the 6D PPO policy. Position-only refinement uses the XYZ PPO policy. The interactive pose example gives each goal 60 s by default. Set `--timeout` to override. On blocked homing, enter `q` to retry or support the arm before entering `disable`.

Run the offline SDK tests with memory-backed motors.

```bash
.venv-hardware/bin/python -m unittest discover -s tests -v
```

With MuJoCo 3.8.1 installed, the tests also execute consecutive XYZ targets through the public SDK against a physics plant.

## Technical Roadmap and Hardware Optimization

This section documents the end-to-end engineering roadmap, root-cause telemetry findings, and hardware validation for **B601-RS (RobStride MIT mode)** and **B601-DM (Damiao MIT mode)**.

### 1. Architecture and Dual-Arm Control Split

| Layer | B601-RS (RobStride RS-06 / RS-00) | B601-DM (Damiao) |
| --- | --- | --- |
| Transport | SocketCAN (`can0`, 1 Mbps) | Serial bridge (`/dev/ttyACM0`, 921600 bps) |
| Standard IK / Pose Control | **MIT mode** (250 Hz fixed-phase, send-first) | **MIT mode** (200 Hz fixed-phase, send-first, 2:1 locked to 100 Hz feedback) |
| Path & Continuous Streaming | RRT-Connect + `ContinuousTrajectoryMotion` (C2 spline) | Same |
| Endpoint Refinement (PolicyIK) | 30 Hz XYZ PPO / 6D PPO + **250 Hz quintic blending and feedforward** | Same (200 Hz `stream_fine`) |
| Dynamics & Feedforward | Identified URDF RNEA dynamics + `<dynamics friction>`/integral shaping + **rotor-phase-locked multi-harmonic `<torque_ripple>` FF** | Calibrated URDF RNEA dynamics + **per-axis `<dynamics friction>` FF** + `<torque_ripple>` + host extra damping + `DM_KI` |
| Hand Guiding (Example 9) | MIT session, gravity FF + low-damping follow (aligned with Seeed) | Same (unified MIT session loading `config/dm_calibration/`) |
| Example 10 parking | 45°/s cap, six zeros, fresh low-speed readings within ±1° per joint | 45°/s cap, `[0, -1, -1, 0, 0, 0]°`, ±5° per joint |

> **Why RS stays on MIT instead of motor-internal POS mode:** On-robot testing showed RobStride `POS_VEL` performs poorly at low speeds compared with MIT. The B601-RS roadmap therefore focuses on **MIT + calibrated dynamics + multi-harmonic cogging cancellation**.

### 2. B601-RS Low-Speed MIT Smoothness Roadmap (5 Stages)

Using telemetry FFT and spatial-order analysis at `15–25°/s`, five successive bottlenecks were isolated and resolved on hardware:

#### Stage 1: Eliminate 1 Mbps CAN Bus Saturation & Loop-Scheduling Stalls
- **Root cause:** At 500 Hz, six motors exchange 6,000 extended CAN frames/s (~87% of 1 Mbps bus load), causing 40–50% `q_ref` speed plunges on 25–32% of samples. Additionally, running `_feedback_tick` (CAN RX + MuJoCo `check_hold` + Pinocchio, 1.5–3.5 ms) *before* `_send_tick` delayed every 10–12 ms send tick and triggered `min(now - last_send, send_period)` clipping (~15% duration overrun and `gap=8.0 ms` warnings).
- **Solution:** Dropped RS `rate` to **250 Hz** (~43% bus load) with fixed-phase scheduling (`next_send += send_period`), raised path feedback to **100 Hz** (`PATH_FEEDBACK_DT = 0.01`) with `pace_from_feedback(q, period)` and `MAX_JOINT_ACCEL = 1.4 rad/s²`, and switched `_loop()` to **send-first** whenever feedback is fresh (`< 33 ms`). Segment durations snapped to <1% of nominal (`X×1: 11.24 → 9.90 s` vs `9.81 s`; `Z×1: 15.90 → 13.99 s` vs `13.87 s`) with **zero `gap` warnings**.

#### Stage 2: Continuous C2 Spline Streaming & Smooth PolicyIK Refinement
- **Root cause:** Point-to-point stops introduced hard transitions; 30 Hz staircase PolicyIK updates and coupled 6D kicks caused visible terminal hitching.
- **Solution:** Added `JointTrajectorySegment` (uniform-phase C2 cubic spline), `ContinuousTrajectoryMotion`, and `PolicyIK.follow_joint_trajectory()`. Upgraded [11_tcp_6axis_sweep.py](../examples/11_tcp_6axis_sweep.py) and [12_tcp_point_orbit.py](../examples/12_tcp_point_orbit.py) to continuous C2 splines anchored at `policy._policy.reference`. At that stage, `move_to_pose` used 250 Hz linear interpolation with velocity feedforward (`stream_fine`) and 6D DLS. See the [current implementation](#pose-control-comparison).

#### Stage 3: Dynamics Identification, Friction/Integral Shaping & MIT Gain Tuning
- **Root cause:** Full Coulomb friction feedforward amplified `tanh` stick-slip near zero-speed reversals (`±3°/s`); aggressive outer integral pulled across reversals; J5 exhibited wrist cable drag.
- **Solution:** Added `friction_scale` (`0.35`), `ki_scale` (`0.2`), and `ripple_scale` (`1.0`) in [rebotarm_rs.yaml](../config/rebotarm_rs.yaml), deadband + speed gating + fast reversal bleed (`INTEGRAL_REVERSE_DECAY = 8.0 /s`) in [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py), and tuned per-joint gains (`kp=[120, 170, 180, 100, 90, 75]`, `kd=[7.5, 15.0, 17.0, 6.8, 5.0, 2.8]`).

#### Stage 4: Single-Unit Multi-Harmonic Cogging Calibration (`full_dynamic_ripple`)
- **Root cause:** Spatial-order scans at `15°/s` revealed dominant magnetic cogging harmonics: **`k=126 / 252`** on RS-06 (J1–J3) and **`k=140 / 240 / 280`** on RS-00 (J4–J6).
- **Solution:** Built [13_ripple_calibrate.py](../examples/13_ripple_calibrate.py) to perform collision-free `6°/s` bidirectional sweeps per joint with joint multi-harmonic regression and fwd/bwd phase-consistency checks, saving `<torque_ripple>` tags directly into the single calibrated URDF ([ReBot_Arm_RS_identified.urdf](../config/rs_calibration/ReBot_Arm_RS_identified.urdf)) loaded via `load_urdf_ripple` in `RSTracking`. This cut cogging velocity ripple by **70–90%**.

#### Stage 5: Rotor-Angle Phase-Locked Feedforward & Loaded J4 Tuning
- **Root cause:** At `k=126` (period `2.86°`) and `k=240` (period `1.50°`), evaluating ripple at `q_ref` suffered `45–60°` phase error whenever tracking lagged by `0.25–0.44°` (creating up to `0.584 Nm` phase error on J3). Under ~1.9 Nm horizontal load, J4's RS-00 slot ripple (`k=240`) also grew slightly above its unloaded calibration value.
- **Solution:** Kept gravity/inertia/friction on smooth `q_ref` while evaluating `torque_ripple` at the per-axis time-extrapolated physical rotor angle `q_rotor = q_meas + v_ref * clip(now - axis_stamps, 0, 0.02)` (zero encoder-velocity noise, zero 100 Hz sawtooth), and adjusted J4 `k=240` from `0.079 Nm` to `0.117 Nm` based on measured `kp·e` residual.

#### Hardware Progression Summary (B601-RS, `15°/s` Low-Speed TCP Sweep `X×1` / `Z×1`)

| Milestone | Max Tracking Err | Send-Gap Warnings (`gap`) | `Z×1` Duration (nom. `13.87 s`) | Visible `1.5–10 Hz` 3D TCP RMS (X / Z) | Visible Peak (X / Z) |
| --- | --- | --- | --- | --- | --- |
| Post 6-axis ripple cal (`q_ref`, feedback-first) | `0.34°` | `8.0 ms` (every segment) | `15.65 s` (~13% stall) | `0.128 mm` / `0.133 mm` | `0.458 mm` / `0.481 mm` |
| Rotor phase-lock + send-first (`phaselock`) | `0.33°` | `6.2–6.4 ms` | `14.00 s` (<1% err) | `0.145 mm` / `0.104 mm` | `0.626 mm` / `0.347 mm` |
| + Loaded J4 `k=240` tuning (final) | **`0.22°`** | **0 warnings (`<6.0 ms`)** | **`13.99 s` (<1% err)** | **`0.140 mm` / `0.116 mm`** | **`0.389 mm` / `0.333 mm`** |

At `15°/s`, `0.11–0.14 mm RMS` sits near the physical floor of planetary gear backlash and RS-00 magnetic encoder nonlinearity; at typical operating speeds (`25–60°/s`), link inertia smooths motion even further.

### 3. B601-DM MIT Control & Hardware Smoothness Roadmap
1. **Unified MIT mode & single-URDF calibration:** [rebotarm_dm.yaml](../config/rebotarm_dm.yaml) removes `POS_VEL` completely and runs uniformly in `arm_control_mode: mit` with `calibration_dir: dm_calibration`, loading the single identified URDF [reBot-DevArm_identified.urdf](../config/dm_calibration/reBot-DevArm_identified.urdf) (embedding identified COM/inertia, `<dynamics friction>`, and `<torque_ripple>`). Running [13_ripple_calibrate.py](../examples/13_ripple_calibrate.py) with `--config rebotarm_dm.yaml` sweeps DM joints at `[0, -45°, -60°, 0, 0, 0]°` and writes `<torque_ripple>` directly into the URDF.
2. **200 Hz 2:1 serial phase-lock & monotonic feedback timestamps:**
   - Dropped DM `rate` from 500/250 Hz to **200 Hz** (5 ms) so it locks cleanly 2:1 to 100 Hz path feedback (10 ms) while relieving 921600-baud USB-CDC bridge traffic, eliminating the 16.7 Hz (60 ms) burst-stall beat seen at 250 Hz.
   - Set `DMBus.MAX_FEEDBACK_AGE = 4 * CONTROL_DT` (133.3 ms) to absorb occasional Linux USB-CDC scheduling spikes, and fixed [rs_bus.py](../rebot_policyik_sdk/rs_bus.py) so repeated feedback sequences retain their first-observed timestamp rather than jittering backwards from `monotonic() - feedback_age_s` clock skew.
3. **Spline velocity FF, host-side extra damping & gentle integral:**
   - Streaming `vel_ff = clip(v_ref, -1.5, 1.5)` cut wrist tracking error by 60–74%.
   - Because Damiao MIT firmware caps wire `kd` at `5.0 Nm·s/rad` (underdamping 40:1 DM-4340P J1–J3 at 2–5 Hz), the controller adds any configured `kd > 5.0` as zero-lag host-side viscous damping on motor velocity feedback, paired with a gentle bounded deadbanded integral (`DM_KI`) to clear static friction offset.
4. **Jacobian Z-axis decomposition & per-axis Stribeck friction FF:**
   - Projecting joint velocity errors through the Z row of the TCP Jacobian isolated ~90% of vertical TCP bounce to **J3 (469 mm/rad lever arm)** exhibiting negative-slope Stribeck friction (`1.59 Nm` at `2–5°/s` vs `1.42 Nm` at `28°/s`).
   - Added per-axis DM `friction_scale: [0.70, 0.45, 0.85, 0.50, 0.55, 0.55]` with `tanh(v / 0.04)` (compensating 75% of J3's real friction without overcompensating J2's `0.56 Nm`), and tuned gains to `kp=[240, 300, 350, 65, 48, 38]`, `kd=[10.5, 11.0, 11.5, 4.5, 2.8, 2.5]`.
5. **Parking tolerance & hand guiding:** Settle confirmation checks `±home_tolerance_deg` (`5°`) around `home_deg=[0, -1, -1, 0, 0, 0]°`; example 9 reuses the calibrated URDF gravity model for Seeed-aligned hand guiding.

#### Hardware Progression Summary (B601-DM, `45°/s` Example 12 Continuous TCP-Pivot Orbit)

| Milestone | Key Changes | `CONE×2` Z / 3D RMS | `PITCH×2` Z / 3D RMS | `YAW×2` Z / 3D RMS | `ROLL×2` 3D RMS |
| --- | --- | --- | --- | --- | --- |
| `v2` | Initial MIT + velocity FF (`kd=5.0`, CAD URDF) | `0.501` / `0.559 mm` | `0.610` / `0.635 mm` | `0.479` / `0.535 mm` | `0.066 mm` |
| `v8` | Identified URDF + 200 Hz lock + host extra damping + `DM_KI` | `0.294` / `0.346 mm` | `0.358` / `0.369 mm` | `0.270` / `0.339 mm` | `0.019 mm` |
| **`v9` (milestone)** | + Per-axis Stribeck friction FF + J2/J3/J4 stiffness boost | `0.244` / `0.301 mm` | `0.261` / `0.273 mm` | `0.243` / `0.303 mm` | `0.015 mm` |
| **`v3` (current best)** | **+ 200 Hz `urdf_rnea` + low-speed Stribeck hump + 18 ms damping LPF + speed-adaptive delay-compensated `DM_KI` + high-$\zeta$ gains** | **phys `0.256 mm`** | **phys `0.213 mm` (pk `0.62 mm`)** | **phys `0.254 mm`** | **`0.026 mm`** |

6. **Point-to-point C2 S-curve deceleration, unified MIT refinement timing & smooth stiction handoff:**
   - **Unified RS/DM pose refinement timing:** Removed legacy `POS_VEL`-era `DM_POSE_RESPONSE_TIME`, `DM_POSE_SETTLE_TIME`, and `self._dm_pose` special cases, fixed [motion.py](../rebot_policyik_sdk/motion.py) so `POSE_BLEND_RESPONSE_FACTOR` only softens PPO while `traversing` (restoring full `FINE_RESPONSE_TIME = 0.30 s` immediately once the path ends), and tightened the final `100 ms` near-rest blend threshold (`≤ 1°/s`) to `1.0×` (`POSE_BLEND_FINAL_WINDOW`).
   - **Long-move C2 S-curve:** [motion.py](../rebot_policyik_sdk/motion.py) switches longer point-to-point `JointSegment` moves (`> 8.6°`, non-homing) to `_scurve` under the same speed and acceleration bounds (`1.4 rad/s²`), halving dwell time inside DM-4340P's `< 8°/s` stick-slip band (`0.50 s → 0.24 s`).
   - **Low-speed stiction pre-load, damping LPF & JIT warmup:** [controller.py](../rebot_policyik_sdk/controller.py) adds speed-adaptive static integral (gentle at cruise, tightening to `0.02°` deadband and higher `DM_KI_STATIC` / `DM_I_LIMIT` near rest, held steady after arrival), passive error-directed Coulomb pre-load on `PlannedMotion` low-speed tails (`5.3 Hz` LPF, `0.023°` deadband, strictly `< Fc`), continuous Stribeck FF through `fine_streaming` with `40 ms` fade-out, `FRICTION_ACCEL_LEAD` scoped to cyclic sweeps, and `DM_DAMPING_VEL_LPF_TAU = 18 ms` (cutting 21–25 Hz velocity-quantization torque spikes > 65%). [policy.py](../rebot_policyik_sdk/policy.py) warms up `pose_actor` TorchScript JIT during init to eliminate first-blend `14 ms` servo stalls.
   - **Hardware result (DM `0.3 0.3 0.3`):** Arrival time `5.85 s → 4.30 s`, PPO evaluations `34 → 17`, peak handoff torque step `1.002 Nm → 0.193 Nm` (`-81%`), final pose accuracy `0.63 mm / 0.04°`; offline `150 g` payload arrives directly with `PPO 0`.
7. **Cartesian linear (`lin`) & real-time servo-loop smoothness fixes (RS & DM):**
   - **Bounded-step time-debt `_send_tick`:** Updated `_send_tick` and fixed-phase scheduling in [controller.py](../rebot_policyik_sdk/controller.py) to keep every single-tick advance `≤ send_period` (preserving the hard `speed / rate` step bound) while carrying up to `2 × send_period` of OS/CAN stall deficit onto catch-up ticks, eliminating lost trajectory time and multi-axis rear-end braking shocks.
   - **Kink-free linear startup & tight knot IK:** Tightened per-knot IK tolerance in [motion_planner.py](../rebot_policyik_sdk/motion_planner.py) (`linear_pose_trajectory`) to `1e-7` (fallback `1.2e-4`), and updated [motion.py](../rebot_policyik_sdk/motion.py) and [controller.py](../rebot_policyik_sdk/controller.py) to plan `uniform`-parameterized linear trajectories directly from the held `reference` after verifying `measured` and `measured → reference` clearance (with cubic start-taper fallback). Reference straightness improved from `2.9–4.1 mm` to `0.005 mm`, startup spline jerk dropped **72–79%**, and mid-path Cartesian TCP speed stays strictly constant (`1.00×`).
   - **DM startup friction & RS reversal parity:** Scoped `DM_STICTION_ERR_GAIN` in [controller.py](../rebot_policyik_sdk/controller.py) to terminal refinement (`not motion.traversing`) to prevent opposite-sign startup friction snaps (`2.03 Nm`), enabled `FRICTION_ACCEL_LEAD` on RS `ContinuousTrajectoryMotion`, and added per-axis `ripple_scale` list support in [hardware_config.py](../rebot_policyik_sdk/hardware_config.py) and [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py).
   - **Continuous-demo boundary anchoring & refreshed RS URDF:** Anchored [11_tcp_6axis_sweep.py](../examples/11_tcp_6axis_sweep.py) (default center updated to `[0.3, 0.0, 0.4] m`, `RPY [0, 0, 0]°`) and [12_tcp_point_orbit.py](../examples/12_tcp_point_orbit.py) splines at `FK(q_center)` to eliminate boundary steps, and updated RS to the freshly identified [ReBot_Arm_RS_identified.urdf](../config/rs_calibration/ReBot_Arm_RS_identified.urdf) with on-robot Examples 13 & 14 calibration.
8. **RS per-harmonic lock-in cogging calibration, wrist host-side LPF damping & end-effector IMU validation:**
   - **Per-harmonic `ripple_scale`, phase lead & 16 Hz ZOH roll-off:** Extended [hardware_config.py](../rebot_policyik_sdk/hardware_config.py) and [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) with nested per-harmonic `ripple_scale`, `ripple_lead_s`, and a 4th-order `16 Hz` frequency roll-off (`RIPPLE_HF_CUTOFF_HZ = 16.0`) to prevent high-speed ZOH/CAN phase inversion. Upgraded Stage 2A in [mit_autotune.py](../rebot_policyik_sdk/mit_autotune.py) and [14_mit_autotune.py](../examples/14_mit_autotune.py) to a **model-free two-point lock-in (`r=0` vs `r=1`)** that fits per-harmonic `ripple_scale` and bidirectional `ripple_lead_s` before running clean friction sweeps, and fixed `--skip-gains` overwriting existing gains.
   - **RobStride `rs-00` wire `kd ≤ 5.0` host-side LPF damping & J3/J4 low-speed Stribeck boost:** [rs_bus.py](../rebot_policyik_sdk/rs_bus.py) enforces the `rs-00` wire `kd` limit (`5.0 Nm·s/rad`), while [controller.py](../rebot_policyik_sdk/controller.py) applies any configured `kd > 5.0` as `250 Hz` `18 ms`-LPF host-side damping and adds `RS_STRIBECK_BOOST = [0, 0, 0.15, 0.35, 0, 0]` to suppress loaded far-reach stick-slip.
   - **End-effector 200 Hz IMU A/B verification:** Twelve controlled A/B trials using a standalone H30MINI IMU mounted on the RS gripper (`X×2` far reach and `PITCH×2`) confirmed that cogging FF cuts `1.5–5.5 Hz` sway by **62%**, friction FF by **30%**, `RS_STRIBECK_BOOST` by **20% accel / 33% gyro**, and `rs-00` host LPF damping by **33% gyro**, while `ki_scale = 0.2` and `kd_J2/J3 = 22` sit at the global optimum. Tuning J4 to `kp=130, kd=5.8` eliminated the `9.3 Hz` resonance peak (`-16.3%` in `PITCH×2` `5.5–15 Hz`; see [rebotarm_rs.yaml](../config/rebotarm_rs.yaml)).
   - **Dual-arm Cartesian linear (`lin Y`) zero-lag optimization & optional IMU tool:** Added `_midpath_friction_accel` in [controller.py](../rebot_policyik_sdk/controller.py) to enable `FRICTION_ACCEL_LEAD` across interior reversals of `PlannedMotion` C2 splines (e.g. `lin` moves and smoothed RRT detours) while keeping terminal stop ramps unaffected; raised `RIPPLE_HF_CUTOFF_HZ` to `26.0 Hz` in [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) to preserve `12.6 Hz` J1 cogging cancellation at `40°/s`; added wrist tracking-lag non-regression guard and J5 `12+28°/s` dual-speed sweeps in [mit_autotune.py](../rebot_policyik_sdk/mit_autotune.py) and [14_mit_autotune.py](../examples/14_mit_autotune.py); and added optional [imu_vibration_diag.py](../tools/imu_vibration_diag.py) supporting passive read-only auto-detection of both Yesense H30MINI and HiPNUC N300PRO IMUs plus Before/After graphical reports. On `(0.3, +0.3, 0.3) ↔ lin (0.3, -0.3, 0.3)`, RS (updated J1/J2/J3 `ripple_scale` + J5 `kp=120, kd=5.3`) cut `5.5–15 Hz` gyro by **15.9% / 17.2%** and `Z_ptp` by **15% / 19%** while simultaneously improving `X×2 / PITCH×2` by **11.9% / 22.7%**; DM (keeping `4310` wrist gains `J4=60/4.2, J5=42/2.2` to avoid small-inertia chatter while enabling `_midpath_friction_accel`) cut `LIN_FWD/BACK` `1.5–5.5 Hz` accel by **11.5% / 12.3%** and `LIN_BACK` `5.5–15 Hz` gyro by **14.6%** (note: always re-run Example 13 after re-zeroing RS encoders to keep `k=126/240` ripple in phase).
9. **Offline IMU pose-dependent modal calibration, full-path EI input shaping & RS/DM full-workspace audit:**
   - **Reach-scheduled 3-impulse EI input shaping with collision-safe fallback:** Added `ModalShaperConfig` (auto-loaded from `calibration_dir/modal_shaper.yaml`, zero runtime IMU dependency) and optional `default_max_joint_speed_deg_s` to [hardware_config.py](../rebot_policyik_sdk/hardware_config.py); added the 3-impulse Extra-Insensitive shaper `make_ei_shaper` (same total delay $T_d$ as ZVD with ~40% wider frequency robustness), `min_ramp_s` jerk-bounded ramp floor, and GIL-yielding collision verification `verify_shaped_segment` to [motion.py](../rebot_policyik_sdk/motion.py); switched `move_linear_pose` to default `chord` parameterization and wired pose-scheduled EI shaping into `move_linear_pose`, `follow_joint_trajectory` (Examples 11/12), and multi-knot `move_to_pose` in [controller.py](../rebot_policyik_sdk/controller.py) (automatically falling back to unshaped splines if tight obstacles block corner rounding).
   - **1-minute offline modal calibration & dual-arm full-audit verification:** Extended [imu_vibration_diag.py](../tools/imu_vibration_diag.py) with `--calibrate-modal` (four-reach `±12 mm` free-ringdown identification writing `modal_shaper.yaml`), `--run-full-audit` (single-pass `Ex10 lin Y + Ex11 6-axis + Ex12 CONE` + 6-axis gravity/friction calibration audit), and `--run-posvel-vs-mit`:
     - **B601-RS** ([rs_calibration/modal_shaper.yaml](../config/rs_calibration/modal_shaper.yaml): `fn=6.64–7.42 Hz`, SNR `12.5–31.4x`, plus aligned `friction_scale=[0.70, 0.60, 0.95, 0.90, 0.80, 0.60]`): cut `STATIC` accel **-41% / -32%**, `LIN_FWD` `1.5–5.5 Hz` gyro **-17.8%** (`1.01 → 0.83°/s`), `LIN_BACK` `5.5–15 Hz` **-14.6%**, `EX11_PITCH` **-28.8%**, and `EX11_ROLL` **-50.0%**, bringing all 6 friction residuals within `0.010–0.066 Nm`.
     - **B601-DM** ([dm_calibration/modal_shaper.yaml](../config/dm_calibration/modal_shaper.yaml): `fn=4.69–6.64 Hz, ζ=0.060`, plus Stage 2A lock-in `ripple_scale` / `ripple_lead_s`): same-trajectory `MIT` vs Seeed LeRobot `POS_VEL (vlim=32)` benchmark confirmed MIT + full FF achieves **>2× lower 1.5–5.5 Hz sway** (`1.28 vs 2.64°/s`) and **8.4× tighter vertical straightness** (`5.14 vs 43.32 mm`), reaching the hardware floor of the 4340P planetary backlash and lightly damped mount stiffness.

### 4. Two-Stage Automatic MIT Gain & Friction Tuner (Example 14)
To help users land directly in the optimal RS/DM smoothness zone right after dropping in their own calibrated URDF, [mit_autotune.py](../rebot_policyik_sdk/mit_autotune.py) and [14_mit_autotune.py](../examples/14_mit_autotune.py) implement a two-stage pipeline:
- **Stage 1 (offline physics initializer, `--offline-only`):** Samples Pinocchio `crba` across the working envelope to compute effective inertia `I_eff = M_ii(q) + I_armature`, TCP Jacobian lever arms, and identified Coulomb friction `Fc`, deriving initial `kp / kd` with 40:1 Stribeck damping margin and strict damping-ratio bounds `[min_zeta, max_zeta]` (preventing both underdamped main-arm resonance and overdamped DM-4310 wrist velocity buzz), phase-locked rate (RS `250 Hz` / DM `200 Hz`), and conservative initial `friction_scale`.
- **Stage 2A (live per-axis friction & drag check):** Runs collision-checked `6°/s` and `20°/s` dense sinusoidal sweeps, regresses real `tau - g(q)`, detects Stribeck negative slope (raising the safe scale up to `0.90` on strong-Stribeck joints while staying conservative on non-Stribeck axes), and flags cable/gravity bias anomalies.
- **Stage 2B (guarded dual-speed closed-loop search):** Updates gains live while stationary via `PolicyIK.set_mit_gains()` / `set_friction_scale()`. For main joints J1–J3, each candidate is scored on a weighted **dual-speed sweep** (slow `6°/s` DM / `8°/s` RS to expose Stribeck stick-slip and cogging + medium `22°/s` DM / `15°/s` RS for dynamic stiffness; pass `--single-speed` for fast runs). Candidate `kp` and `kd` searches run symmetrically inside `[min_zeta, max_zeta]`, scoring multi-band TCP wobble (`1.5–6 / 6–15 / 15–40 Hz`) from **16-bit encoder position residuals (`q_meas - q_ref`)** plus a `10–35 Hz` velocity-buzz guard for light DM-4310 motors (leaving RS immune to velocity noise) and a **≥5% non-regression gate**.
- **Hardware validation:** Validated on both arms, with DM `4340P` bounds tightened to `kp_max=260, kd_max=15.0, min_zeta=0.68` so single-axis tuning never over-stiffens extended multi-axis poses — the RS test used `kp=[150, 215, 215, 125, 130, 105]`, `kd=[14, 20, 22, 5.5, 6.5, 4.6]`, `friction_scale=[0.65, 0.30, 0.65, 0.70, 0.55, 0.40]`; the DM test used `kp=[195, 230, 240, 68, 50, 52]`, `kd=[13, 14, 14.5, 4.5, 2.0, 2.2]`, `friction_scale=[0.90, 0.65, 0.85, 0.50, 0.70, 0.75]` (see [rebotarm_rs.yaml](../config/rebotarm_rs.yaml) and [rebotarm_dm.yaml](../config/rebotarm_dm.yaml)).

### 5. IK Planning, Closed-Loop Robustness & Cartesian Linear Motion (P0 / P1)
Following single-URDF MIT unification and servo GC freezing, two focused optimization passes (P0 / P1) strengthened IK planning, disturbance recovery, and Cartesian motion:
1. **Automatic re-approach on recoverable refinement stalls (P0-1):** [motion.py](../rebot_policyik_sdk/motion.py) and [controller.py](../rebot_policyik_sdk/controller.py) separate recoverable stalls (`RefinementStalled(recoverable=True)`, e.g. leaving the 6 mm local region under load or stalling progress) from unsafe actor proposals (`recoverable=False`, e.g. step-limit violations or non-finite outputs). Recoverable stalls automatically trigger one fresh re-approach to the verified IK endpoint (reported in `diagnostics["reapproaches"]`), while unsafe proposals abort immediately to hold.
2. **Loaded DM tail-end pose blending (P0-2):** In the final `250 ms` of deceleration near rest (axis speed `≤ 2°/s`), the blend entry threshold drops from `1.5×` to `1.15×` (`POSE_BLEND_TAIL_ENTRY_RATIO`), eliminating stop-and-restart behavior on DM under a `150 g` payload (`reference_restarts: 1 → 0`, peak post-path command velocity step halved) with zero false triggers under lighter loads.
3. **Online anti-phase cogging guard (P0-3):** [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) adds `RipplePhaseGuard` on both RS and DM feedback ticks. During near-constant-speed travel (`|v| ∈ [4, 35]°/s`, `|a_ref| ≤ 0.35 rad/s²`) with significant modeled ripple (`rms ≥ 0.08 Nm`, travel `≥ 20°`), an axis is smoothly muted over `0.15 s` (with a prompt to re-run example 13) only when BOTH regression slope `α < -0.25` and Pearson correlation `r < -0.45` persist for `0.40 s`.
4. **Direct-edge fast path & upgraded numerical IK (P1-1):** [motion_planner.py](../rebot_policyik_sdk/motion_planner.py) short-circuits `path_to()` whenever `edge_valid(start, postures[0])` passes (skipping OMPL in `~1.4 ms`); `solve_ik()` uses active-set joint-limit projection, singularity-adaptive LM damping, and backtracking line search (`~0.4 ms` per solve); `goal_postures()` adds a minimum singular value $\sigma_{\min}$ penalty to branch ranking while preserving fast local-branch early exit.
5. **Multi-segment RRT C2 spline smoothing (P1-2):** [motion.py](../rebot_policyik_sdk/motion.py) adds `HardwareGeometry.smooth_path()` and `JointTrajectorySegment.tail_limits()`. Multi-segment RRT detours (`>= 3` waypoints, including homing detours) are rounded off-thread at blend ratios `0.30 → 0.16 → 0.08` using chord-length parameterization (`parameterization="chord"`) and full `edge_valid` curve verification so the arm glides continuously through corners without stopping, falling back to piecewise edges if narrow clearances block the curve. Time-sampled sinusoidal trajectories (examples 11/12) and linear moves keep uniform parameterization (`parameterization="uniform"`) to avoid turnaround cusps.
6. **Collision-checked Cartesian linear motion (P1-3):** Added `PolicyIK.move_linear_pose()`, `RebotArmEndPose.move_linear_pose()`, interactive `lin x y z [roll pitch yaw]`, and [15_cartesian_square_lin.py](../examples/15_cartesian_square_lin.py) (front YZ vertical square and base XY horizontal square with vertical-downward tool orientation, supporting `--planes`, `--cycles 0` continuous looping, and `--no-refine`). Continuous seeded 6D IK samples the SE(3) geodesic at `5 mm / 2°` steps and verifies limits, branch continuity, every edge, and the full C2 spline interior before moving (preserving the verified linear spline via a short `start_bridge` even if encoders drift slightly during planning). With `refine=True` (default), it hands off seamlessly into 6D PolicyIK blending and `< 1 mm / 1°` dwell confirmation.

## Train PPO

The simulation environment uses Python 3.12, MuJoCo 3.8.1, Stable-Baselines3 2.9.2 and CPU PyTorch 2.9.1. The lockfile targets Linux x86-64.

```bash
uv sync --frozen --python 3.12
uv run --frozen python -m rebot_policyik.train --steps 1000000 --out runs/rs
```

The nominal RS start is `[0, 80, 75, 0, 0, 0]°`, with TCP near `[0.5011, 0, 0.4048]` m. Reachable goals are sampled by perturbing joints by up to 32°, 18°, 20°, 12°, 20° and 10°, then checking FK, contact and TCP height above 5 cm. A start override changes the initial posture. The sampling region remains around the nominal posture.

To train a single start and goal, specify both. The example starts about 96.5 mm away.

```bash
uv run --frozen python -m rebot_policyik.train \
  --start-deg 0 80 75 0 0 0 --goal 0.472 -0.055 0.331 \
  --steps 65536 --out runs/my-point
```

Goals and tolerances use metres. The default tolerance for a new policy is 0.01 m. Choose a fresh output directory. PPO rounds up to complete batches of 256 steps per environment. Look for `policy.zip`, intermediate weights in `checkpoints/` about every 50,000 steps, and episode metrics in `monitor/*.monitor.csv`.

To continue a policy, use `--resume`. `--steps` then specifies additional samples. Historical examples below assume the named checkpoints already exist.

```bash
uv run --frozen python -m rebot_policyik.train \
  --resume runs/multigoal-demo/policy.zip --steps 300000 --out runs/rs-continued
```

## Parallel sampling

With `--parallel --envs 4`, four MuJoCo processes use different seeds and feed a single PPO learner. The step count is the aggregate across environments. With in-process sampling, the environments step sequentially.

```bash
uv run --frozen python -m rebot_policyik.train \
  --resume runs/multigoal-demo/policy.zip --parallel --envs 4 \
  --tensorboard --steps 100000 --out runs/rs-parallel
```

Replace `--tensorboard` with `--render` to draw each worker in the same window. Real-time rendering limits throughput.

## Watch training

The desktop viewer lays four arms out in a 2×2 grid. Green dots are the goals. Each panel reports TCP error in mm. The title shows the sample count. Drag to rotate, scroll to zoom and press Space to pause. Closing the window or pressing Esc finishes the run and saves the latest completed update.

```bash
uv run --frozen python -m rebot_policyik.train \
  --resume runs/multigoal-demo/policy.zip --parallel --envs 4 \
  --steps 16384 --render --out runs/rs-visual
```

The replay shows four parallel environments as training resumes from the RS checkpoint, then the DM checkpoint. Each panel reports its own tool position error.

![Four parallel PPO environments for RS and DM](assets/train-xyz.gif)

Omit `--resume` to start from random weights. Use `--tensorboard` for headless curves.

Both visualization modes write to `tensorboard/` inside the run directory. In another terminal run the following command.

```bash
uv run --frozen tensorboard --logdir runs --host 127.0.0.1 --port 6006 --reload_interval 2
```

In Scalars, inspect `rollout/ep_rew_mean`, `rollout/success_rate` over up to 100 completed episodes and `reach/final_mean_error_mm` for the current rollout. Four environments produce 1,024 samples per rollout. [Local TensorBoard](http://127.0.0.1:6006/)

## Evaluate

Evaluation uses the checkpoint's task and deterministic actions. Use held-out seeds to measure generalization. Add `--details` to see metrics per episode.

```bash
uv run --frozen python -m rebot_policyik.evaluate runs/multigoal-demo/policy.zip --episodes 100 --seed 10000
```

The bundled XYZ policies each run one episode with seed `10005`. Each model samples its own goal. The log plot shows position error in millimetres for RS in white and DM in red. Values below 0.001 mm sit on the bottom line.

![Tool paths and position errors in a four-second XYZ evaluation episode for RS and DM](assets/eval-xyz.gif)

To reproduce a fixed-goal run, point to its saved checkpoint.

```bash
uv run --frozen python -m rebot_policyik.evaluate runs/fixed-demo/policy.zip --episodes 1
```

Override `--start-deg` or `--goal`, force goal sampling with `--random-goals` or open a viewer with `--render`.

```bash
uv run --frozen python -m rebot_policyik.evaluate runs/rs/policy.zip \
  --start-deg 0 80 75 0 0 0 --goal 0.472 -0.055 0.331 --episodes 1 --render
```

Each episode lasts up to 4 s. Contact ends it early as a failure. Normal mode scores mean TCP distance over the last second. Precision mode scores the maximum. Detailed output includes `end_error_mm`, `tail_mean_mm` and `success`. Evaluation tolerance changes scoring.

### Precision mode

Resume with `--precision` for a 1 mm training tolerance. Inside 75 mm the policy reduces reference increments and applies velocity damping. The reward favors staying near the goal and penalizes leaving the 10 mm region. The mode is stored with the checkpoint.

```bash
.venv/bin/python -m rebot_policyik.train \
  --resume runs/rs-grid-20261203-100526/policy.zip --precision \
  --envs 4 --steps 32768 --seed 8421 --out runs/my-precision
.venv/bin/python -m rebot_policyik.evaluate runs/my-precision/policy.zip \
  --episodes 100 --seed 20000
```

In detailed results, `held_all_tail_steps` counts episodes within tolerance for all final 30 samples. `reexited_10mm` counts episodes that left 10 mm after entering. `median_settle_s` measures time to final entry among episodes that settled. Use the same `--tolerance 0.001` for comparisons.

### Servo-feedback policy

With `--servo-feedback`, offline calibration fits local TCP motion and servo response. Beyond 130 mm the approach action dominates. From 130 to 60 mm it blends with feedback. Inside 60 mm the layer uses TCP error and recent joint velocities to compute increments. The exported actor has 44 inputs.

To reproduce refinement from a trained 1 mm policy, or evaluate the bundled result, run the following commands.

```bash
.venv/bin/python -m rebot_policyik.train \
  --resume runs/rs-precision-32k/policy.zip --servo-feedback \
  --steps 16384 --envs 4 --seed 17431 --out runs/my-servo-feedback
.venv/bin/python -m rebot_policyik.evaluate models/rs/b601_rs_ppo.zip \
  --seed 91000 --episodes 5 --render
```

A servo-feedback checkpoint already contains its calibration. Resume it directly. The original RS evaluation used a 0.1 mm final-window criterion. [Historical DLS benchmark](../runs/rs-servo-16k/benchmark.py)

In the archived 200-goal simulation (248,656 training steps, seeds 91000–91199), both controllers stayed within 0.1 mm over the last second. Median time to settle inside 0.1 mm was 0.77 s for PolicyIK and 1.48 s for the fixed-parameter DLS baseline. Re-exits were 0 and 15 respectively. These measurements used a fixed start, stationary goals and no sensor noise. [Held-out results](../runs/rs-servo-16k/holdout-paired.json) · [Earlier goals](../runs/rs-servo-16k/previous-paired.json)

### Live comparison

In a desktop terminal, type base-frame XYZ in metres. The left arm uses a local implementation of Seeed's Pinocchio position IK. For typed goals the right arm defaults to the hybrid controller. Each side keeps its own joint state, velocity and references between goals. Enter `q` to close or press R in the viewer to reset after contact.

```bash
./compare-ik.sh --interactive
```

The replay shows RS first, then DM. The plot tracks tool position error in millimetres on a logarithmic scale. White follows Pinocchio on the left and red follows RRT-Connect + PolicyIK on the right.

![Pinocchio and PolicyIK paths and tool errors on RS and DM](assets/compare-ik.gif)

Both sides use the same MuJoCo plant, servo limits, gains, torque limits and gravity compensation. The baseline solves once per goal from the measured pose. `ik_failed`, `timeout` and `contact` distinguish solver failure, motion timeout and physical contact in the JSON report.

For consecutive goals, the hybrid controller allows up to 30 simulated seconds per goal. Both sides need 7 consecutive samples within 1 mm. Select `--controller policy` for the standalone policy and its 15 s sequence horizon. Reports include planned segments, handoff error and refinement steps.

```bash
./compare-ik.sh --headless --goal 0.46 0.03 0.36 --goal -0.1679559 -0.012525 0.3996063
```

For independent random goals the default comparison uses the standalone policy, a fixed start and a 4 s episode. The final second must remain within 0.1 mm without contact. Use `--headless --seed 91000 --episodes 200 --output new.json` to save results. [Hybrid sequence](../runs/rrt-connect/continuous.json) · [Policy sequence](../runs/rs-servo-16k/seeed-aligned-sequence.json)

The comparison follows upstream revision `131dcf2`. Set `PINOCCHIO_SITE` to a compatible site-packages directory containing Pinocchio if it is installed outside the simulation environment.

### Encoder preflight

The preflight reads six axes at 30 Hz. On RS it reads mechPos register 0x7019. The +Z rehearsal then runs the installed SDK on memory-backed motors.

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow --output runs/my-first-shadow.json
```

This offline preflight replay uses recorded RS encoder data. The red line shows simulated tool displacement along the base Z axis toward a 5 mm lift.

![Simulated RS displacement and tool error during the 5 mm lift](assets/shadow-lift.gif)

The report stores 120 frames in `live_shadow`. `tolerated_zero_readings` records readings inside the selected zero allowance. `outside_joint_details` identifies out-of-range joints and angles. Failed checks return exit code 2. Replay models a tolerated negative zero reading as a constant encoder offset applied to both feedback and joint references.

On a previously checked RS zero position the minimum readings were −0.07813° on J2 and −0.11230° on J3. The following command runs preflight and, only upon success, starts the physical lift example. Use it with the workspace clear and the operator ready at the arm.

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow \
  --output "runs/up5-hybrid-$(date +%Y%m%d-%H%M%S).json" && \
.venv-hardware/bin/python examples/policyik_xyz.py --up-5mm
```

Replay starts at the final measured posture. It tests a 5 mm lift at up to 0.05 rad/s per axis. Both RS and DM plants replay MIT gains and calibrated gravity feedforward. Checks cover sample timing, contact, downward excursion above 1 mm, upward travel above 6 mm, lateral motion above 2 mm and final-second error above 1 mm. Every simulated servo cycle is saved. Override the SDK interpreter with `--reader-python`.

Use `--from-capture` to rehearse entirely offline. Use a new output path. For a machine-readable summary on stdout add `--json`. The complete report is always written to `--output` after evaluation.

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow --from-capture runs/my-first-shadow.json --output runs/rs-hybrid-replay.json
```

### Offline RS MIT callback

The RS-only diagnostic exports a deterministic actor, replays recorded encoders and moves 5 mm along base +Z in MuJoCo. All six motor handles are in-memory recorders.

```bash
.venv/bin/python -m rebot_policyik.verify_rs_mit --capture runs/my-first-shadow.json
```

Add `--from-capture` to begin at the recorded posture instead of the nominal training start.

The callback updates at 30 Hz and uses RS gains at the configured MIT rate, with zero desired velocity and gravity feedforward. [RS trial callback](../rebot_policyik/rs_mit_trial.py)

Save a verified actor to a new file with `--save-actor PATH`. The callback accepts `RSMITTrial(actor_path, latest, holding_reference, hold)`. The owner supplies timestamped feedback and a hold callback. The trial lasts 4 s with references capped at 0.05 rad/s per axis, then returns to the hold callback.

### Historical simulation results

- A 98,304-step multi-goal policy succeeded on 100/100 held-out goals at 10 mm tolerance. The mean final-second error across episodes was 0.78 mm.
- The 65,536-step fixed-goal policy reduced a 96.5 mm start error to a final-second mean of 0.15 mm. Zero reference increments gave 67.63 mm.

## RS policy design

Observations include accumulated joint references, tracking error and local-frame position error at two scales. Action gain decreases near the goal. The reward accounts for distance, progress and sustained time within tolerance. Position servos track joint references under gravity and torque limits. [PolicyIK paper](https://arxiv.org/abs/2611.05372) · [Authors' implementation](https://github.com/Tinaliu0123/PolicyIK)

In one RS hardware trial from near zero to `0.3 0.3 0.3`, encoder FK reported `0.299603 0.300020 0.299917` m, an estimated error of 0.41 mm. Failure-and-hold recovery was tested separately with simulated motors through a reachable goal, a rejected goal, another reachable goal and operator-requested homing. [Model provenance](../models/THIRD_PARTY_MODELS.md)
