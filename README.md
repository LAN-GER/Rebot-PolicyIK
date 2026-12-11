# Rebot-PolicyIK

简体中文 · [English](README.en.md)

Rebot-PolicyIK 为 reBot B601-RS 和 B601-DM 提供六轴逆运动学控制。输入基座系目标位置或位姿，RRT-Connect 为整条机械臂规划避碰路径，PolicyIK 在目标附近根据关节反馈精调。仓库附带两款机械臂各自的 PPO 权重，可以直接在 MuJoCo 中试用。

**版本**　训练与仿真 0.1.0 · 真机 SDK 0.6.0

## 在仿真中输入第一个目标

在 Linux x86-64 图形桌面安装 uv 后，从仓库根目录运行以下命令。

```bash
uv sync --frozen --python 3.12
.venv/bin/python -m rebot_policyik.sim_xyz
```

默认加载 RS。在启动窗口的终端里输入 `0.48 -0.04 0.38` 并回车，这三个数是基座系的绝对 XYZ，单位为米。到位后可以继续输入下一组坐标。输入 `q`，模拟机械臂回到停放位后退出。

**切换机械臂**时，编辑根目录下的 [config/rebotarm.yaml](config/rebotarm.yaml)，把 `hardware_yaml` 设为 `rebotarm_rs.yaml` 或 `rebotarm_dm.yaml`，然后重启程序。仿真、训练和真机示例共用这个选项。单次运行也可用 `--config rebotarm_dm.yaml` 指定型号。

## 实时对比两种 IK

```bash
./compare-ik.sh --interactive
```

在终端输入一个 XYZ，窗口左侧使用 Pinocchio 纯位置 IK，右侧使用 RRT-Connect + PolicyIK。连续输入目标可以观察两条路径和末端误差。此命令需要 Python 3.12 可导入的 Pinocchio。若已装在另一个兼容环境，可将 `PINOCCHIO_SITE` 指向包含 `pinocchio/` 的 site-packages 目录。

## 在真机上使用

从仓库根目录安装 SDK。RS 默认使用 SocketCAN 的 `can0`，DM 默认使用串口 `/dev/ttyACM0`。连接前核对型号与通道，并为运动和回零留出净空。DM 当前已通过仿真和模拟驱动验证，实机验证仍待完成。[RS 配置](config/rebotarm_rs.yaml) · [DM 配置](config/rebotarm_dm.yaml)

```bash
python3.10 -m venv .venv-hardware
.venv-hardware/bin/python -m pip install -e ./rebot_policyik_sdk
```

先运行只读预检。它采集六轴编码器，在模拟电机上预演上移 5 mm。检查通过后，下列命令会启动真机示例。

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow \
  --output "runs/shadow-$(date +%Y%m%d-%H%M%S).json" && \
.venv-hardware/bin/python examples/7_arm_ik_control.py
```

- **输入目标**　`x y z` 保持当前末端姿态，`x y z roll pitch yaw` 指定完整位姿。位置用米，角度用弧度。只控制位置、允许末端自由转向时，使用 [纯位置示例](examples/policyik_xyz.py)。
- **查看状态**　`state` 显示六个关节角，`end_state` 显示末端位姿。可恢复的目标错误会显示原因，机械臂保持位置，等待下一次输入。
- **退出**　`q` 规划回零，确认稳定后失能。若回零受阻且仍能保持，清空路径后输入 `q` 重试。支撑好机械臂后可输入 `disable` 手动失能。

### 动力学配置与辨识文件

使用辨识动力学或重力前馈前，在硬件环境安装一次前馈依赖。

```bash
.venv-hardware/bin/python -m pip install -e "./rebot_policyik_sdk[dynamics]"
```

**辨识位姿控制（示例 10）**

每次辨识完成后，停止当前控制程序，将同一次导出的 **一个 URDF 和一个关节动力学 YAML** 放入 [config/rs_calibration/](config/rs_calibration/)（RS）或 [config/dm_calibration/](config/dm_calibration/)（DM），替换上一组。可直接保留导出文件名。程序每次启动时读取对应目录中的一对文件，并打印实际路径和模式。模型网格、MJCF 和辨识报告无需复制。

```bash
# RS（默认）
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py --check-only
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py

# DM（加载 config/dm_calibration/，位速模式 POS_VEL）
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py --config rebotarm_dm_dynamics.yaml --check-only
.venv-hardware/bin/python examples/10_rs_calibrated_pose.py --config rebotarm_dm_dynamics.yaml
```

`--check-only` 会在连接电机前完成加载和离线校验并退出。正常运行时的目标输入和回零操作与示例 7 相同。用示例 7 时也可传入 `--config rebotarm_rs_dynamics.yaml` 或 `--config rebotarm_dm_dynamics.yaml`。

RS 的 MIT 增益与低速平顺性参数在 [RS 动力学配置](config/rebotarm_rs_dynamics.yaml) 中设置（`tracking_gains.kp/kd`、`friction_scale`、`ki_scale`、`ripple_scale`），重启后生效。RS 默认使用 **250 Hz 固定相位发送 + 发送拍优先调度** 以避免 1 Mbps CAN 拥塞，并支持单机多谐波齿槽转矩前馈（`full_dynamic_ripple`）与转子角锁相。[RS 动力学配置](config/rebotarm_rs_dynamics.yaml) · [DM 动力学配置](config/rebotarm_dm_dynamics.yaml)

**RS 齿槽脉动单机标定与连续运动示例（示例 11–13）**

```bash
# 示例 13：RS 六轴单机多谐波齿槽转矩快速标定（写入 config/rs_calibration/joint_dynamics.yaml）
.venv-hardware/bin/python examples/13_rs_ripple_calibrate.py --check-only
.venv-hardware/bin/python examples/13_rs_ripple_calibrate.py --joints 1 2 3 4 5 6

# 示例 11：六轴 TCP 连续 C2 样条往复测试（支持 --max-joint-speed-deg-s、--axes、--log-csv）
.venv-hardware/bin/python examples/11_tcp_6axis_sweep.py --max-joint-speed-deg-s 15 --axes x z --repeats-per-axis 1

# 示例 12：围绕固定 TCP 定点的连续姿态摆动与圆锥轨道测试
.venv-hardware/bin/python examples/12_tcp_point_orbit.py
```

完整的 RS 低速 MIT 平顺性优化与 DM 位速控制技术路线见 [开发文档与技术路线](docs/development-notes.md#技术路线与真机优化记录)。

### DM 位速控制

```bash
.venv-hardware/bin/python examples/7_arm_ik_control.py --config rebotarm_dm.yaml
```

DM 的六轴 IK、保持和回零默认使用 `POS_VEL`（[DM 配置](config/rebotarm_dm.yaml) 与 [DM 动力学配置](config/rebotarm_dm_dynamics.yaml) 均使用 `arm_control_mode: posvel`）。在 DM 基础配置的 `joints[].pos_vel` 中设置位置环、速度环和每轴速度上限。位速指令只包含目标角和速度上限；[config/dm_calibration/](config/dm_calibration/) 中已包含实测辨识的 DM 动力学文件，会在示例 9（MIT 重力补偿）中作为重力模型加载，并可通过示例 10 `--check-only` 离线校验。[DM 配置](config/rebotarm_dm.yaml) · [DM 辨识目录](config/dm_calibration/) · [开发文档](docs/development-notes.md#动力学配置和增益)

DM 的 J2 零位反馈默认可到 +2°，首次保持指令最高仍为 0°。控制器会用实测角度检查当前位置到保持指令之间的碰撞。回零停放判稳按配置的停放参考 `home_deg`（DM 为 `[0, -1, -1, 0, 0, 0]°`）检查各轴实测误差在 ±2° 以内。

### 手动拖动与重力补偿

示例 9 为 RS 和 DM 单独启动 MIT 会话，用当前六轴编码器角度计算重力前馈力矩 `g(q)`，通过 MIT 模式发送给电机。反馈与力矩计算为 30 Hz，RS 默认以 250 Hz、DM 默认以 500 Hz 发送 MIT 指令。启动时托住空载机械臂。在当前姿态接管后，程序用 0.5 秒从保持增益过渡到柔顺增益，随后关节参考跟随手动拖动。补偿精度取决于模型和负载，拖动时请托住机械臂并留出净空。[示例代码](examples/9_gravity_compensation.py) · [Seeed 参考实现](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/reBotArm_control_py/controllers/gravity_compensation.py)

```bash
.venv-hardware/bin/python examples/9_gravity_compensation.py --config rebotarm_rs_dynamics.yaml
```

输入 `tau` 查看 J1–J6 的模型重力力矩（N·m），`hold` 固定当前位置，`guide` 恢复拖动。停稳并清空回程路径后输入 `q`，控制器按所选型号规划回零（示例默认回零参考速度上限为 45°/s），确认停稳到位后失能。拖动时的柔顺增益来自各型号基础配置的 `gravity_compensation`，保持时会恢复所选配置的逐轴 MIT 增益。DM 若要在此示例使用 [config/dm_calibration/](config/dm_calibration/) 中的辨识重力模型和 MIT 保持增益，安装前馈依赖后传入 `--config rebotarm_dm_dynamics.yaml`。

手动拖动和原位保持直接使用实测关节角。输入 `q` 时，控制器按 URDF 的关节范围规划回零。若当前位置超出回零范围，控制器保持当前位置并提示原因。

拖动或回零期间若程序出错，只要六轴反馈仍有效且能安全发送保持指令，机械臂就锁定当前姿态，终端显示原因。拖动暂停后可输入 `guide` 恢复，回零暂停后可输入 `q` 重试。若反馈持续过期、驱动报告故障或保持指令无法安全执行，控制器会请求失能。

### 已使用 Seeed 示例 7 的工程

激活原工程的 Python 环境，在本仓库根目录执行 `python -m pip install -e ./rebot_policyik_sdk`。将六轴 IK 脚本中这两处导入的前缀从 `reBotArm_control_py` 换为 `rebot_policyik_sdk`。

```python
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
```

使用 `RebotArm()` 会读取本项目的选型配置。若原来显式传入硬件 YAML，请改为本项目对应的配置。继续使用原有的 `ctrl.start()`、`ctrl.move_to_ik(...)` 和 `ctrl.end()`。兼容范围为示例 7 的六轴位姿控制，RS 默认使用 MIT，DM 默认使用位速模式。夹爪由应用单独管理。[完整示例](examples/7_arm_ik_control.py)

## 训练与评估

以下命令用 RS 权重续训，在一个窗口查看四个并行环境，再评估本次生成的策略。训练输出目录须为新目录。

```bash
.venv/bin/python -m rebot_policyik.train --config rebotarm_rs.yaml \
  --resume models/rs/b601_rs_ppo.zip --parallel --envs 4 --render \
  --steps 16384 --out runs/rs-next
.venv/bin/python -m rebot_policyik.evaluate runs/rs-next/policy.zip \
  --config rebotarm_rs.yaml --episodes 32 --tolerance 0.001
```

训练 DM 时，将配置换为 `rebotarm_dm.yaml`、权重换为 `models/dm/b601_dm_ppo.zip`，并为训练和评估指定对应输出路径。从零训练可省略 `--resume`。

[开发记录与实验结果](docs/development-notes.md) · [模型来源](models/THIRD_PARTY_MODELS.md)
