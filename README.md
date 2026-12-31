# Rebot-PolicyIK

![B601-RS 和 B601-DM 的 PolicyIK 逆运动学示意图，展示六个关节和末端到达目标的轨迹](docs/assets/policyik-cover.png)

<p align="center">
  <img src="https://img.shields.io/badge/PolicyIK-v0.1.0-E43824.svg" alt="PolicyIK 训练与仿真 v0.1.0" />
  <img src="https://img.shields.io/badge/MuJoCo-3.8.1-teal.svg" alt="MuJoCo 3.8.1" />
  <img src="https://img.shields.io/badge/Python-3.12%20%2F%203.10-blue.svg" alt="Python 3.12 / 3.10" title="训练与仿真使用 Python 3.12，真机 SDK 示例使用 Python 3.10" />
  <img src="https://img.shields.io/badge/SDK-v0.6.0-brightgreen.svg" alt="真机 SDK v0.6.0" />
  <br />
  <img src="https://img.shields.io/badge/Platform-Linux%20x86--64-orange.svg" alt="Linux x86-64" />
</p>

<p align="center"><strong>MuJoCo 仿真 · RRT-Connect · 6D PolicyIK · MIT 控制 · 自动标定</strong></p>

简体中文 · [English](README.en.md)

Rebot-PolicyIK 为 reBot B601-RS 和 B601-DM 提供六轴逆运动学控制。输入基座系目标位置或位姿，RRT-Connect 为整条机械臂规划避碰路径，PolicyIK 在目标附近根据关节反馈精调。仓库附带两款机械臂各自的 PPO 权重，可以直接在 MuJoCo 中试用。

**动力学前馈**　RS 和 DM 直接用 Pinocchio 计算重力和逆动力学力矩，SDK 安装时无需下载辨识工具。更换实现后，[12 组 MuJoCo 对照仿真](docs/development-notes.md#pinocchio-前馈验证)的各项报告指标均与原实现一致。

**位姿控制更新**　RS 和 DM 现在分别使用独立的六维 PPO 权重。末端接近目标时，控制器可在路径减速期间开始修正，减少停下后再次起动的情况。[与上一版的对比及 24 组仿真结果](docs/development-notes.md#位姿控制改动对比)

## 在仿真中输入第一个目标

在 Linux x86-64 图形桌面安装 uv 后，从仓库根目录运行以下命令。

```bash
uv sync --frozen --python 3.12
.venv/bin/python -m rebot_policyik.sim_xyz
```

默认加载 RS。在启动窗口的终端里输入 `0.48 -0.04 0.38` 并回车，这三个数是基座系的绝对 XYZ，单位为米。到位后可以继续输入下一组坐标。输入 `q`，模拟机械臂回到停放位后退出。

下图并排回放 RS 和 DM 的仿真。到达第一个目标后，两款机械臂依次移向 `0.32 0.30 0.56` 和 `0.38 -0.28 0.24`，最后回到停放位。动图中红点表示目标，白线记录末端轨迹。

![RS 和 DM 在 MuJoCo 中依次到达三个 XYZ 目标并回到停放位](docs/assets/sim-xyz.gif)

**切换机械臂**时，编辑根目录下的 [config/rebotarm.yaml](config/rebotarm.yaml)，把 `hardware_yaml` 设为 `rebotarm_rs.yaml` 或 `rebotarm_dm.yaml`，然后重启程序。仿真、训练和真机示例共用这个选项。单次运行也可用 `--config rebotarm_dm.yaml` 指定型号。

## 实时对比两种 IK

```bash
./compare-ik.sh --interactive
```

在终端输入一个 XYZ，窗口左侧使用 Pinocchio 纯位置 IK，右侧使用 RRT-Connect + PolicyIK。连续输入目标可以观察两条路径和末端误差。此命令需要 Python 3.12 可导入的 Pinocchio。若已装在另一个兼容环境，可将 `PINOCCHIO_SITE` 指向包含 `pinocchio/` 的 site-packages 目录。

动图先展示 RS，再展示 DM。下方曲线按对数刻度显示末端位置误差（mm），白线对应左侧的 Pinocchio，红线对应右侧的 RRT-Connect + PolicyIK。

![RS 和 DM 的两种 IK 轨迹与末端误差对比](docs/assets/compare-ik.gif)

## 在真机上使用

从仓库根目录安装 SDK。RS 默认使用 SocketCAN 的 `can0`，DM 默认使用串口 `/dev/ttyACM0`。连接前核对型号与通道，并为运动和回零留出净空。RS 与 DM 均已完成真机 MIT 控制与连续轨迹实测验证。[RS 配置](config/rebotarm_rs.yaml) · [DM 配置](config/rebotarm_dm.yaml)

```bash
python3.10 -m venv .venv-hardware
.venv-hardware/bin/python -m pip install -e ./rebot_policyik_sdk
```

> **推荐真机标定与上手顺序**：① 电机机械零位校准 → ② 导入上游动力学辨识 URDF 并离线校验 → ③ **示例 13**（单机多谐波齿槽标定）→ ④ **示例 14**（分轴摩擦/齿槽锁相 + MIT 自动调参）→ ⑤（可选，临时贴 H30MINI IMU）离线姿态模态标定生成 `modal_shaper.yaml`（标定完即可拆掉 IMU）→ ⑥ 跑只读预检后运行 **示例 10 / 9 / 11 / 12**。
> *日常变动速查：重校零点后重跑 ③→④(`--skip-gains`)；更换夹爪/负载重跑 ②→④→⑤；更换桌面/底座仅重跑 ⑤。*

### 动力学配置与辨识文件

[RS](config/rebotarm_rs.yaml) 和 [DM](config/rebotarm_dm.yaml) 都通过 `calibration_dir` 加载辨识后的 URDF。SDK 直接调用 [Pinocchio](rebot_policyik_sdk/dynamics.py) 计算重力补偿和运动中的逆动力学前馈（RNEA），再按控制阶段叠加摩擦和齿槽转矩补偿。辨识工具只在离线生成 URDF 时使用。

1. 使用 [Parameter-Identification](https://github.com/hopcan/Parameter-Identification) 完成本机动力学参数辨识，停止当前控制程序；
2. 将 **RS** 或 **DM** 导出的**单个辨识 URDF 文件**（辨识惯量、质心与 `<dynamics friction>` 摩擦参数均内嵌于 URDF 中）分别放入 [config/rs_calibration/](config/rs_calibration/) 或 [config/dm_calibration/](config/dm_calibration/)，替换上一份（保留导出文件名即可，模型网格、MJCF 和辨识报告无需复制）；
3. 用 `--check-only` 在连接电机前离线加载并校验辨识文件与控制模式：

```bash
# RS（默认，通过 config/rebotarm.yaml 指向 rebotarm_rs.yaml）
.venv-hardware/bin/python examples/10_policyIK_pose.py --check-only

# DM（加载 config/dm_calibration/，MIT 控制 + 辨识动力学前馈）
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml --check-only
```

### 单机齿槽标定与 MIT 自动调参（示例 13、14）

放入新机械臂的辨识 URDF 后，建议先完成本机标定，再运行后续控制示例：

1. **示例 13（单机多谐波齿槽转矩标定，必做/推荐）**：在无碰撞姿态下慢速双向扫动，直接把每轴 `<torque_ripple>` 系数写入当前辨识 URDF（RS/DM 均内置在线错相自保护 `RipplePhaseGuard`；**重校零点后必须重跑**）。
2. **示例 14（两阶段 MIT 自动调参）**：基于辨识 URDF 估算物理初值，阶段 2A 双向锁相拟合分轴 `friction_scale`、`ripple_scale`、`ripple_lead_s`，阶段 2B 真机闭环寻优 `kp / kd`，带安全护栏与 `.bak` 备份写回配置 YAML（仅重校摩擦/齿槽时可加 `--skip-gains`）。
3. **离线 IMU 姿态模态标定（可选，运行时零 IMU 依赖）**：临时粘贴 H30MINI IMU 跑 1 分钟脉冲衰减标定，写入 `config/<arm>_calibration/modal_shaper.yaml`，SDK 自动对直线与连续轨迹启用按臂展查表的 3 脉冲 EI 输入整形（跑完即可拆下 IMU）。

```bash
# 1. 示例 13：RS / DM 六轴单机多谐波齿槽标定
.venv-hardware/bin/python examples/13_ripple_calibrate.py --check-only
.venv-hardware/bin/python examples/13_ripple_calibrate.py --joints 1 2 3 4 5 6
# DM 传入 --config rebotarm_dm.yaml
.venv-hardware/bin/python examples/13_ripple_calibrate.py --config rebotarm_dm.yaml --check-only
.venv-hardware/bin/python examples/13_ripple_calibrate.py --config rebotarm_dm.yaml --joints 1 2 3 4 5 6

# 2. 示例 14：两阶段 MIT 自动调参（先离线/空跑检查，确认后再正式写回配置）
# 仅离线物理估算初值（不连真机；加 --apply 可直接写回初值）
.venv-hardware/bin/python examples/14_mit_autotune.py --offline-only
.venv-hardware/bin/python examples/14_mit_autotune.py --config rebotarm_dm.yaml --check-only
# 真机两阶段自动调参（--dry-run 仅试验不写回；--skip-gains 仅做阶段 2A 摩擦与齿槽锁相）
.venv-hardware/bin/python examples/14_mit_autotune.py --from-current --dry-run
.venv-hardware/bin/python examples/14_mit_autotune.py --config rebotarm_dm.yaml --skip-gains

# 3. （可选）离线 IMU 姿态模态标定与全场景体检（完成后可拆下 IMU）
.venv-hardware/bin/python tools/imu_vibration_diag.py --calibrate-modal --config rebotarm_rs.yaml --imu-port auto
.venv-hardware/bin/python tools/imu_vibration_diag.py --run-full-audit --config rebotarm_rs.yaml --imu-port auto
```

RS 的 MIT 增益（`joints[].kp/kd`）与低速平顺性参数（`friction_scale`、`ki_scale`、`ripple_scale`）统一在 [RS 配置](config/rebotarm_rs.yaml) 中设置，重启后生效。RS 默认使用 **250 Hz 固定相位发送 + 发送拍优先调度** 以避免 1 Mbps CAN 拥塞，支持 `full_dynamic_ripple` 与转子角锁相。完整的 RS/DM MIT 控制与低速平顺性优化技术路线见 [开发文档与技术路线](docs/development-notes.md#技术路线与真机优化记录)。

### 运行真机预检与控制示例（示例 10–12）

完成辨识 URDF 加载与示例 14 调参后，先运行只读预检：它采集六轴编码器，在模拟电机上预演上移 5 mm。下图使用已有的 RS 编码器记录离线回放预检，红线表示模拟末端沿基座 Z 轴的位移。

![RS 模拟上移 5 mm 的位移曲线与末端误差](docs/assets/shadow-lift.gif)

预检通过后即可启动 **示例 10**（六维位姿与直线控制）：

```bash
# RS（默认）
.venv/bin/python -m rebot_policyik.hardware_shadow \
  --output "runs/shadow-$(date +%Y%m%d-%H%M%S).json" && \
.venv-hardware/bin/python examples/10_policyIK_pose.py

# DM
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml
```

- **输入目标**　`x y z` 保持当前末端姿态，`x y z roll pitch yaw` 指定完整位姿；加 `lin` 前缀（`lin x y z [roll pitch yaw]`）可沿**带碰撞校验的笛卡尔直线**运动（SDK 对应 `arm.move_linear_pose(...)` / `ctrl.move_linear_pose(...)`）。位置用米，角度用弧度。只控制位置、允许末端自由转向时，使用 [纯位置示例](examples/policyik_xyz.py)。
- **查看状态**　`state` 显示六个关节角，`end_state` 显示末端位姿。可恢复的目标错误会显示原因，机械臂保持位置，等待下一次输入。
- **退出**　`q` 规划回零，确认稳定后失能。若回零受阻且仍能保持，清空路径后输入 `q` 重试。支撑好机械臂后可输入 `disable` 手动失能。

示例 10 每个目标默认限时 60 秒。路径、精调和回零的每轴参考速度上限分别为 40°/s、5°/s 和 45°/s。`--max-joint-speed-deg-s` 调整路径上限（`0 < v ≤ 90°/s`），精调上限取路径上限与 5°/s 中的较小值。用 `--timeout` 调整目标时限。

示例 10 默认在最后一段减速时尝试融合 **6D PolicyIK PPO** 修正。末端进入 6 mm 局部范围后，控制器根据速度和持续跟踪误差决定是否提前修正。直接到位时跳过精调。示例 11 和 12 仅在移到中心点时使用这套控制，之后沿原有样条运动。

| 示例 10 选项 | 用途 |
| --- | --- |
| 默认 | 到位后只提示保持位置，输入 `end_state` 查看实测位姿 |
| `--details` | 单行显示耗时、位置与姿态误差、PPO 推理次数及融合次数 |
| `--verbose` | 查看配置、逐轴跟踪误差、交接时的速度和力矩变化 |
| `--no-pose-blend` | 等路径结束再按需运行六维 PPO，便于对照 |

`--details` 输出示例

```text
已到位，保持位置 / Holding · 6.81 s · 误差 0.30 mm / 0.02° · PPO 48（融合 11）
```

**连续轨迹测试示例（示例 11、12）**：完成上述标定和定点验证后，可用示例 11 和 12 观察六轴连续 C2 样条的跟踪与平顺效果：

```bash
# 示例 11：六轴 TCP 连续 C2 样条往复测试（支持 --max-joint-speed-deg-s、--axes、--log-csv）
.venv-hardware/bin/python examples/11_tcp_6axis_sweep.py --max-joint-speed-deg-s 15 --axes x z --repeats-per-axis 1

# 示例 12：围绕固定 TCP 定点的连续姿态摆动与圆锥轨道测试（RS / DM 均支持）
.venv-hardware/bin/python examples/12_tcp_point_orbit.py
.venv-hardware/bin/python examples/12_tcp_point_orbit.py --config rebotarm_dm.yaml --max-joint-speed-deg-s 45

# 示例 15：笛卡尔直线（lin）在正面（YZ）与基座面（XY 垂直朝下）画正方形（--cycles 0 一直画，Ctrl+C 回零）
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --check-only
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --log-csv runs/square.csv
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --wrist-240 on --log-csv runs/square_240_on.csv
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --wrist-240 off --log-csv runs/square_240_off.csv
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --j5-240-lead-ms 3 --j6-240-scale 0.75 --check-only
.venv-hardware/bin/python examples/15_cartesian_square_lin.py --planes front base --cycles 0
```

示例 15 用 `--log-csv` 随新反馈记录六轴数据（运动中约 100 Hz）。前 26 列与示例 11、12 一致。`t_s` 是记录线程读取快照的时刻，`step` 标记平面、起点或边及轮次，例如 `FRONT_START (c1)`、`BASE_E3 (c1)`。`q_ref` 是快照时的参考角，`q_meas` 是实测角。角度单位为 rad，`dq` 为 rad/s，`tau` 为 N·m。日志不含回零，`--check-only` 不写文件。

`--wrist-240 on` 沿用 J5、J6 各自的 240 阶参数，`off` 仅在本次运行中屏蔽这两项。显式指定开关要求两轴都有已启用的 240 阶辨识项。省略开关时，可以只调一轴。单轴参数可与 `on` 同用，不能与 `off` 同用。

- `--j5-240-scale`、`--j6-240-scale` 分别设置高频衰减前的幅值比例，范围 0–1。0 关闭该轴 240 阶，1 使用 URDF 辨识幅值。
- `--j5-240-lead-ms`、`--j6-240-lead-ms` 分别设置该阶的绝对提前量，范围 0–25 ms。填 0 仍保留反馈帧龄补偿。

未指定的值沿用配置。140 阶、其余关节、高频衰减、相位保护和限幅逻辑不变。可先用 `--check-only` 核对启动时打印的比例和提前量。参数只对本次进程生效，CSV 列保持原顺序，建议在文件名中标明试验参数。

各轴列名后缀 `i` 为 1–6。时间均用主机单调时钟，以记录开始为零点，单位为秒。前 56 列保持原顺序，新增力矩列与 `q_ref_sync_i` 取自同一次发送，按反馈频率采样，不对力矩插值。

| 列名 | 含义 |
| --- | --- |
| `t_feedback_s_i` | SDK 根据 MotorBridge 帧龄还原的主机收帧时刻，电机内部采样时刻未知 |
| `feedback_seq_i` | 单轴反馈帧序号。同一轴序号重复表示复用上一帧 |
| `t_ref_s_i` | 截至该轴收帧时，最近一次成功调用 MIT 发送接口的返回时刻 |
| `q_ref_sync_i` | 该次发送的参考角 |
| `q_ref_interp_i` | 按相邻两次发送时刻对参考角线性插值，估计收帧时的连续轨迹 |
| `tau_cmd_i` | 传给 MIT 发送接口的最终力矩指令（N·m），电机反馈力矩另见 `tau_i` |
| `tau_ripple_i` | 波纹补偿总贡献（含偏置，N·m） |
| `tau_ripple_140_i`、`tau_ripple_240_i` | 140、240 阶各自的指令贡献（N·m），包含相位提前、频率衰减、保护和软件限幅的影响 |
| `ripple_guard_i` | 该次实际使用的波纹保护倍率，未走波纹补偿时为 0 |
| `tau_limited_i` | 该轴本次总力矩触发软件限幅为 1，否则为 0 |

每项贡献按同一拍保留和去掉该项时最终指令的差值计算。饱和时各阶贡献未必相加等于总贡献。日志只反映主机发送接口，无法测得驱动器内部的量化和限幅。

例如分析 J5，按 `feedback_seq_5` 去重，以 `t_feedback_s_5` 为时间轴，计算 `q_ref_sync_5 - q_meas_5`。对比连续轨迹时可改用 `q_ref_interp_5`。缺少所需发送记录时对应字段为 `nan`，例如末帧可能缺少用于插值的下一次发送。同步未扣除总线传输或电机响应延迟。

无需连接机械臂即可用辨识 URDF [对比分阶段精调和连续融合](docs/development-notes.md#使用辨识参数的-mujoco-仿真)。以下命令分别给 RS 和 DM 末端附加 100 g 仿真负载。

```bash
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --payload-kg 0.1
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml --payload-kg 0.1
```

两款机械臂各带 100 g 仿真负载，保持初始姿态移向 `0.3 0.3 0.3`。左侧在路径结束后按需精调，右侧允许在减速时开始精调。本次 DM 两侧都直接到位，均耗时 3.35 秒。

![RS 和 DM 带载位姿控制的分阶段与连续融合对比](docs/assets/sim-pose.gif)

### DM MIT 控制

```bash
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml
```

DM 的六轴 IK、保持、手动拖动与回零统一使用 **MIT 模式**。`arm_control_mode: mit`、`rate: 200` 与 `calibration_dir: dm_calibration` 由型号配置指定。200 Hz 发送循环与 100 Hz 路径反馈严格按 2:1 锁相，优先发送指令。

运动时，SDK 直接用 [DM 辨识 URDF](config/dm_calibration/reBot-DevArm_identified.urdf) 计算 RNEA 刚体力矩，并按控制阶段叠加分轴摩擦前馈（`friction_scale`）、齿槽前馈（`<torque_ripple>`）、样条速度前馈和限幅积分。配置的 `kd` 超过达妙协议上限 5.0 时，主机侧补足阻尼。[DM 配置](config/rebotarm_dm.yaml) · [DM 辨识目录](config/dm_calibration/) · [开发文档](docs/development-notes.md#动力学配置和增益)

DM 配置允许 J2、J3 的零位反馈分别达到 +2° 和 +3°，两轴的位置指令上限为 0°。位姿控制退出时，DM 的停放目标为 `home_deg: [0, -1, -1, 0, 0, 0]`，逐轴判稳容差为 `home_tolerance_deg: 5.0`，单位均为度。

**RS 回零**保持六轴 0°。六轴零位指令全部发出后，控制器在 0.5 秒内等待各轴的新反馈，要求每轴误差不超过 1°。若配置的容差更小，采用更小的值。位姿控制还要求各轴速度不超过 0.05 rad/s，示例 9 的手拖回零没有这项到位条件。未确认时，控制器会在能够安全保持的情况下等待操作员处理。

RS 全零时 Link2 和 Link5 的模型间隙约为 0.793 mm。仅这两条连杆之间采用 0.5 mm 的最小间隙，其余受检部件保留原有裕量。腕部偏转或零点偏差仍可能触发保护。编码器反馈在允许范围内时也要通过碰撞检查。

#### DM 从折叠位置启动

示例 10 和 12 会自动检查启动姿态，无需额外参数。J3 实测角在 **−3° 到 +3°（含两端）** 时，控制器优先将 J3 保持在 −1°。若 J3 已经展开得更多，则先尝试保持当前角度。目标间距不足时，程序会在模型中尝试继续展开，验证整段路径后才使能电机。

起抬只允许解除启动时已有的 `link2 ↔ link4` 和 `link2 ↔ link5` 接触。每对连杆分离后立即恢复检查。J3 保持在 −0.5° 或以下、完整碰撞检查连续通过 100 毫秒后，程序才进入正常控制。

**零点附近为什么会提示间距不足？** 报错中的 `gap` 是模型算出的间距，`margin` 是要求预留的距离。比如 `gap=1.130 mm` 表示模型中仍有空隙，但小于 1.500 mm 的余量。参见[启动诊断与离线验证](docs/development-notes.md#dm-折叠启动与间距诊断)。

### 手动拖动与重力补偿

示例 9 为 RS 和 DM 单独启动 MIT 会话，用当前六轴编码器角度和辨识重力模型计算重力前馈力矩 `g(q)`，通过 MIT 模式发送给电机。拖动期反馈与重力更新为 100 Hz，RS 默认以 250 Hz、DM 默认以 200 Hz 发送 MIT 指令。启动时托住空载机械臂。在当前姿态接管后，程序用 0.5 秒从保持增益过渡到柔顺增益，随后关节参考跟随手动拖动。补偿精度取决于模型和负载，拖动时请托住机械臂并留出净空。[示例代码](examples/9_gravity_compensation.py) · [Seeed 参考实现](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/reBotArm_control_py/controllers/gravity_compensation.py)

```bash
# RS（默认）
.venv-hardware/bin/python examples/9_gravity_compensation.py
# DM
.venv-hardware/bin/python examples/9_gravity_compensation.py --config rebotarm_dm.yaml
```

输入 `tau` 查看 J1–J6 的模型重力力矩（N·m），`hold` 固定当前位置，`guide` 恢复拖动。停稳并确认路径净空后输入 `q` 开始回程，参考速度上限为 45°/s。拖动时的柔顺增益来自配置的 `gravity_compensation`，保持时会恢复各轴 MIT 增益。

手动拖动和原位保持直接使用实测关节角。示例 9 从实测姿态沿五次曲线直接回到配置的停放位。RS 按实测姿态接管，回程中逐步检查下一条指令和惯性滑行路径。遇到模型阻挡会暂停，能够保持时等待操作员处理，不会自行绕行。操作者仍需监护回程并确认净空。

拖动或回零期间若程序出错，只要六轴反馈仍有效且能安全发送保持指令，机械臂就锁定当前姿态，终端显示原因。拖动暂停后可输入 `guide` 恢复，回零暂停后可输入 `q` 重试。若反馈持续过期、驱动报告故障或保持指令无法安全执行，控制器会请求失能。

### 已使用 Seeed 示例 7 的工程

激活原工程的 Python 环境，在本仓库根目录执行 `python -m pip install -e ./rebot_policyik_sdk`。将六轴 IK 脚本中这两处导入的前缀从 `reBotArm_control_py` 换为 `rebot_policyik_sdk`。

```python
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
```

使用 `RebotArm()` 会读取本项目的选型配置。若原来显式传入硬件 YAML，请改为本项目对应的配置。继续使用原有的 `ctrl.start()`、`ctrl.move_to_ik(...)` 和 `ctrl.end()`。兼容范围为六轴位姿控制，RS 与 DM 均统一使用带辨识动力学前馈的 MIT 模式。夹爪由应用单独管理。[完整示例](examples/10_policyIK_pose.py)

## 训练与评估

**六维位姿**　示例 10 使用 `*_pose.pt` 推理。下面用对应的 RS 检查点续训 20 次更新。DM 将 `--arm` 改为 `dm`，检查点改为 `models/dm/b601_dm_pose_ppo.pth`。请选用新的输出目录。[训练方法与评估指标](docs/development-notes.md#六维位姿精调)

```bash
.venv/bin/python -m rebot_policyik.train_pose --arm rs \
  --resume models/rs/b601_rs_pose_ppo.pth --updates 20 --out runs/pose-rs-next
```

动图用随附权重回放局部模型的 48 步评估。每个点代表一组任务，横轴是位置误差，纵轴是姿态误差。白点同时满足 1 mm 和 1° 两项容差，右上角显示达标数量。

![六维局部评估第 48 步，RS 有 977 组达标，DM 有 972 组达标，各 1024 组](docs/assets/eval-pose.gif)

**纯位置 XYZ**　以下命令用 RS 权重续训，在一个窗口查看四个并行环境，再评估本次生成的策略。

```bash
.venv/bin/python -m rebot_policyik.train --config rebotarm_rs.yaml \
  --resume models/rs/b601_rs_ppo.zip --parallel --envs 4 --render \
  --steps 16384 --out runs/rs-next
.venv/bin/python -m rebot_policyik.evaluate runs/rs-next/policy.zip \
  --config rebotarm_rs.yaml --episodes 32 --tolerance 0.001
```

下图依次展示 RS 和 DM 从各自权重续训时的四个并行环境。每格显示该环境的末端位置误差。

![RS 和 DM 的四环境并行 PPO 采样](docs/assets/train-xyz.gif)

训练 DM 时，将配置换为 `rebotarm_dm.yaml`、权重换为 `models/dm/b601_dm_ppo.zip`，并为训练和评估指定对应输出路径。从零训练可省略 `--resume`。

下图用随附的 XYZ 权重各评估一个回合（随机种子 `10005`）。两款机械臂分别采样目标。下方曲线按对数刻度显示位置误差（mm），白线为 RS，红线为 DM，低于 0.001 mm 的值画在底线上。

![RS 和 DM 在四秒 XYZ 评估回合中的轨迹和位置误差](docs/assets/eval-xyz.gif)

## 项目结构

```text
rebot-PolicyIK/
├── config/                     # 机械臂选型与真机配置（均默认加载参数辨识文件）
│   ├── rebotarm.yaml           # 默认型号选择（指向 RS 或 DM 配置）
│   ├── rebotarm_rs.yaml        # B601-RS 250 Hz MIT 增益与动力学前馈配置
│   ├── rebotarm_dm.yaml        # B601-DM 200 Hz MIT 增益与动力学前馈配置
│   ├── rs_calibration/         # RS 辨识 URDF（惯量/摩擦/齿槽）与可选 modal_shaper.yaml
│   └── dm_calibration/         # DM 辨识 URDF（惯量/摩擦/齿槽）与可选 modal_shaper.yaml
├── examples/                   # 真机运行、标定与自动调参示例
│   ├── 9_gravity_compensation.py   # 示例 9：MIT 重力补偿手动拖动
│   ├── 10_policyIK_pose.py         # 示例 10：6D 位姿与笛卡尔直线（lin）控制
│   ├── 11_tcp_6axis_sweep.py       # 示例 11：六轴 TCP 连续 C2 样条往复测试
│   ├── 12_tcp_point_orbit.py       # 示例 12：围绕固定 TCP 定点连续摆动/圆锥轨道
│   ├── 13_ripple_calibrate.py      # 示例 13：RS / DM 单机多谐波齿槽转矩标定
│   ├── 14_mit_autotune.py          # 示例 14：两阶段自动 MIT 增益与摩擦调参
│   ├── 15_cartesian_square_lin.py  # 示例 15：笛卡尔直线（lin）正面与基座面画正方形
│   └── policyik_xyz.py             # 自由姿态纯 XYZ 位置控制示例
├── rebot_policyik_sdk/         # 独立可安装的真机控制 SDK（pip install -e）
│   ├── controller.py           # 250/200 Hz 固定相位发送优先 MIT 主控循环
│   ├── motion.py               # C2 S 曲线 / 样条规划、末端融合与碰撞安全护栏
│   ├── motion_planner.py       # 数值 IK、直线快速通道与 OMPL RRT-Connect 避障
│   ├── policy.py / pose_io.py  # TorchScript 策略加载与 6D 残差推理
│   ├── dynamics.py             # RS / DM 共享的 Pinocchio 重力补偿和 RNEA 前馈
│   ├── rs_bus.py               # RS（SocketCAN）/ DM（串口桥）MIT 通信与反馈校验
│   ├── rs_tracking.py          # URDF 摩擦/齿槽加载、RS 跟踪与在线错相自保护
│   ├── mit_autotune.py         # 两阶段离线物理估算与闭环寻优核心库
│   └── actuator.py / controllers.py  # Seeed 示例 7 兼容接口封装
├── rebot_policyik/             # 离线训练、评估与 MuJoCo 仿真包（Python 3.12）
│   ├── train_pose.py           # 六维位姿局部 PPO 策略训练与 TorchScript 导出
│   ├── train.py / evaluate.py  # 纯位置 XYZ PPO 策略训练、并行采样与评估
│   ├── sim_xyz.py / sim_pose.py    # 交互式 XYZ 仿真与辨识动力学带载对比仿真
│   ├── compare.py / live_compare.py # Pinocchio IK 与 PolicyIK 离线/实时对比
│   └── hardware_shadow.py / sdk_shadow_plant.py # 只读真机预检与 MuJoCo 影子电机模型
├── models/                     # RS / DM 的 URDF、MuJoCo 碰撞网格及预训练 PPO 权重
│   ├── rs/                     # B601-RS 模型与权重（*_pose.pt、*_ppo.zip 等）
│   ├── dm/                     # B601-DM 模型与权重（*_pose.pt、*_ppo.zip 等）
│   └── THIRD_PARTY_MODELS.md   # 模型来源与许可说明
├── docs/                       # 中英文开发文档、基准数据与演示动图
│   ├── development-notes.md    # 中文开发记录、技术路线与实验结果
│   ├── development-notes.en.md # English development notes & roadmap
│   ├── pinocchio-comparison.csv # Pinocchio 前馈替换前后的 12 组仿真对照
│   ├── pose-comparison.csv     # 位姿控制 24 组离线仿真基准对比数据
│   └── assets/                 # README 使用的仿真与评估动图
├── tests/                      # 离线单元测试与回归验证套件（硬件 SDK + 仿真）
├── tools/                      # 离线碰撞 MJCF 构建与可选末端 IMU 诊断工具
│   ├── build_dm_model.py       # 从 DM URDF 和网格分别生成动态仿真与规划 MJCF
│   ├── sync_rs_scene.py        # 同步 RS 夹爪、关节与外观并重建 SDK 碰撞模型
│   ├── build_sdk_collision.py  # 从 RS 网格生成带夹爪包络的 SDK 独立碰撞 MJCF
│   └── imu_vibration_diag.py   # 可选末端 IMU（H30MINI/N300PRO）离线模态标定、全场景体检与 A/B 出图工具
├── compare-ik.sh               # 一键启动 Pinocchio 与 PolicyIK 实时对比脚本
└── pyproject.toml              # 仿真与训练环境依赖配置（uv 管理）
```

[开发记录与实验结果](docs/development-notes.md) · [模型来源](models/THIRD_PARTY_MODELS.md)
