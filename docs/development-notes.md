# Rebot-PolicyIK 开发记录

[项目首页](../README.md) · [English](development-notes.en.md)

**版本**　训练与仿真 0.1.0 · 真机 SDK 0.6.0

终端同时显示中文和英文。示例 10 加 `--verbose`、纯位置示例加 `--details` 可查看逐轴运动诊断，评估加 `--details` 可查看逐回合指标。影子预检默认显示结论和报告路径，脚本需读取标准输出 JSON 时请加 `--json`。命令行遇到未处理异常时会显示一行原因。开发调试时可设置 `POLICYIK_DEBUG=1` 查看该异常的调用栈。下列命令仅查询版本。

```bash
.venv/bin/python -m rebot_policyik.train --version
.venv-hardware/bin/python examples/10_policyIK_pose.py --version
```

用 MuJoCo 和 PPO 分别训练 reBot B601-RS 和 B601-DM，并通过 Python SDK 控制六轴真机。运动时，RRT-Connect 在关节空间规划整臂路径，PolicyIK 在目标附近闭环精调。纯位置策略跟踪基座系绝对 XYZ，六维策略同时跟踪位置和姿态，RS 控制 Seeed 模型的 `gripper_end`，DM 控制 `end_link`。

## 位姿控制改动对比

以 [`aa62f78`](https://github.com/LAN-GER/Rebot-PolicyIK/commit/aa62f7800246a9d018f163f44fd20c6b80adb687) 为基线。示例 10 接近目标时，旧控制器先结束路径，再根据剩余误差启动精调。即使每次修正都很小，速度指令也可能在归零后重新增大。新版允许在减速期间修正持续的跟踪误差。

| 环节 | 上一版 | 当前默认 |
| --- | --- | --- |
| 位姿修正 | 六维阻尼最小二乘法（DLS）决定关节增量 | RS、DM 分别用六维 PPO 决定关节增量 |
| 精调交接 | 路径结束后再判定 | 最后 400 ms 内满足条件即可融合，路径结束后继续未完成的修正 |
| 修正曲线 | 每个 30 Hz 周期内线性插值 | 叠加 100 ms 五次曲线，保持位置、速度和加速度连续 |
| 位姿反馈 / 精调决策 | 精调时反馈降至 30 Hz | 持续以 100 Hz 反馈，30 Hz 决策 |
| 示例 10 精调速度上限 | 15°/s | 5°/s，路径和回零仍为 40°/s 和 45°/s |
| 仿真动力学 | 仿真本体使用原模型惯量，控制器已有辨识前馈 | 仿真本体也使用辨识质量、质心、惯量和关节动力学 |
| 示例 10 到位输出 | 状态和位姿，`--details` 打印逐轴诊断 | 默认只提示保持，`--details` 显示单行摘要，`--verbose` 保留完整诊断 |

规划仍使用数值 IK 和 RRT-Connect。限位、碰撞检查和到位判稳继续生效。示例 11、12 复用位姿控制移动到中心点，后续样条与回零均不参与融合。自由姿态 XYZ 使用独立的位置策略。

### 同一辨识模型下的对照

每款机械臂从回零角出发，保持初始姿态，目标为基座系 `0.3 0.3 0.3` m。路径限速 40°/s，到位容差 1 mm 和 1°，静止判稳 200 ms。末端分别附加 0、50、100、150 g，控制器不预知附加载荷。每种组合运行一次，共 [24 组数据](pose-comparison.csv)。

将旧版 SDK 接入当前仿真器，沿用旧版精调参数。新版的分阶段模式（`staged_ppo`）与融合模式（`blended_ppo`）只切换 `pose_blend`。要单独看融合的影响，请比较这两行。`--no-pose-blend` 仍使用新版六维 PPO 和五次曲线。

| 机型 / 负载 | 控制方式 | 到位时间 (s) | 位置 / 姿态误差 (mm / °) | 重启次数 | 速度指令最大单拍变化 (°/s) | 前馈力矩最大单拍变化 (N·m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RS / 100 g | 旧版 DLS | 4.448 | 0.857 / 0.156 | 2 | 0.635 | 0.067 |
| RS / 100 g | 分阶段 PPO | 4.660 | 0.452 / 0.086 | 1 | 0.044 | 0.025 |
| RS / 100 g | 融合 PPO | 4.532 | 0.602 / 0.114 | 0 | 0.019 | 0.017 |
| DM / 150 g | 旧版 DLS | 4.550 | 0.969 / 0.192 | 2 | 0.586 | 0.369 |
| DM / 150 g | 分阶段 PPO | 5.240 | 0.628 / 0.147 | 1 | 0.018 | 0.011 |
| DM / 150 g | 融合 PPO | 5.240 | 0.628 / 0.147 | 1 | 0.018 | 0.011 |

重启次数统计从基础轨迹结束到判稳期间，六轴速度指令同时为零后又有轴变为非零的次数。单拍变化取同一时段内所有关节相邻两次发送差值的绝对最大值。这些指标描述指令变化，无法据此判断实物是否完全停住或测出振动幅度。

- **RS** 在 100 g、150 g 下各提前融合 10 次，重启次数均降至 0。100 g 下融合比分阶段快 128 ms，位置误差多 0.15 mm，仍在容差内。与旧版相比，到位慢 84 ms。
- **DM** 在 150 g 下未触发提前融合，两种新版模式结果相同。新版指令变化减小，到位比旧版慢 690 ms，仍有一次重启。
- **其余负载** 下三种模式的到位结果一致，均未出现重启。仿真采用固定周期和理想反馈。[复跑新版两种模式及仿真限制](#使用辨识参数的-mujoco-仿真)

### RS 真机记录

示例 10 输入 `0.3 0.4 0.4` m，保持输入时的姿态。实机日志记录到位用时 6.81 s，编码器正解的位置误差 0.30 mm、姿态误差 0.02°。共推理 48 次，其中 11 次修正叠加到路径上，首次修正时名义轨迹还剩 339 ms。这次记录验证了提前融合确实发生。目标点与上表不同，且缺少同条件的旧版真机记录，无法量化实机减振幅度。

## 选择 RS 或 DM

训练、交互仿真、实时 IK 对比、影子预检和真机示例 10 共用选型配置。默认是 RS。使用 DM 时，修改 `hardware_yaml` 后重启程序。[选型配置](../config/rebotarm.yaml)

```yaml
hardware_yaml: rebotarm_dm.yaml
```

两款机械臂的仿真模型、PPO 训练权重和真机推理权重分别在 [models/rs/](../models/rs/) 和 [models/dm/](../models/dm/)。两款机械臂的官方 STL 分别存放在各自的 `meshes/` 下，DM 规划用的凸包内嵌在 `dm_arm.xml` 中。

实时预览 Seeed IK 与 PolicyIK 的 DM 对比可运行 `./compare-ik.sh --config rebotarm_dm.yaml --interactive`。

切回 RS 时填 `rebotarm_rs.yaml`。DM 的串口、MIT 增益和停放角度在 [config/rebotarm_dm.yaml](../config/rebotarm_dm.yaml) 中设置。也可给单次运行传 `--config rebotarm_dm.yaml` 或 `--config rebotarm_rs.yaml`。两款使用各自的关节坐标、限位、末端坐标系、碰撞模型和 PPO 权重。RS 使用 SocketCAN，DM 使用 921600 波特的串口桥，串口路径默认为 `/dev/ttyACM0`。六轴位姿控制、保持、手动拖动与回零中，RS 与 DM 均统一使用 MIT 模式与辨识动力学前馈。夹爪由应用单独控制。[Seeed 官方 DM 配置](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/config/rebotarm_dm.yaml)

选好型号后，在项目根目录运行交互仿真：

```bash
.venv/bin/python -m rebot_policyik.sim_xyz
```

DM 预览显示由官方碰撞网格生成的凸分片，手指覆盖整个开合行程。

## 六维位姿精调

`move_to_pose` 在末段减速期间或路径结束后按需调用 `b601_<arm>_pose.pt`。示例 10 在只输入 XYZ 时也保持当前姿态。六维误差由基座系平移差和最短旋转向量组成，旋转权重为 0.1 m/rad。雅可比奇异值分解提供六个正交运动方向。模型的 60 维输入包含 6 个奇异值、6 个误差分量、36 个关节方向系数、6 个关节速度和上一次实际接受的 6 个修正量。策略为各方向预测响应，输出六轴关节增量。规划阶段仍使用数值 IK，精调阶段只采用模型输出。限速、限位、局部范围、每拍碰撞检查和到位判稳仍由控制器执行。

```bash
.venv/bin/python -m rebot_policyik.train_pose --arm dm --out runs/pose-dm
.venv/bin/python -m rebot_policyik.train_pose --arm rs --out runs/pose-rs
.venv/bin/python -m rebot_policyik.train_pose --arm dm --resume models/dm/b601_dm_pose_ppo.pth --updates 20 --out runs/pose-dm-next
```

训练用 MuJoCo 采样无接触的关节姿态对并用正运动学数据预训练，再在局部线性近似下用 PPO 训练。每次更新含 128 个并行环境的 32 步，随机化跟踪延迟、响应和低速摩擦。奖励兼顾位置、姿态、轨迹偏移、速度以及相邻动作的一阶和二阶差分。训练输出 `pose_ppo.pth`、TorchScript 模型和 `metrics.json`。评估统计 1024 组独立初始任务在第 48 步同时达到 1 mm 和 1° 的数量，未模拟完整接触动力学，也不等同于真机到位率。

动图使用随附权重，按 RS 和 DM 统一的 0.30 秒响应时间回放局部模型的 48 步评估。每个点代表一组任务，横轴是位置误差，纵轴是姿态误差。白点同时满足 1 mm 和 1° 两项容差，右上角显示达标数量。

![六维局部评估第 48 步，RS 有 977 组达标，DM 有 972 组达标，各 1024 组](assets/eval-pose.gif)

用 `PolicyIK(config_path="rebotarm_dm.yaml", pose_actor_path="runs/pose-dm/b601_dm_pose.pt")` 指定新权重。型号、格式及输入输出不兼容时会在连接前拒绝加载。示例 10 用 `--verbose` 查看精调次数和策略名称，或读取 `diagnostics["refinement_policy"]`。执行位姿精调时值为 `pose_ppo`，自由姿态精调时为 `xyz_ppo`，没有推理时不设此项。

## 纯位置策略训练

在一个窗口预览四个并行环境并**续训**时，选择与机械臂对应的命令。新目录保存 PPO checkpoint 和该型号的 TorchScript 策略。旧 RS checkpoint 仍可续训，错配型号会在训练前报错。

```bash
# DM
.venv/bin/python -m rebot_policyik.train --config rebotarm_dm.yaml --resume models/dm/b601_dm_ppo.zip --envs 4 --parallel --render --steps 16384 --out runs/dm-next
# RS
.venv/bin/python -m rebot_policyik.train --config rebotarm_rs.yaml --resume models/rs/b601_rs_ppo.zip --envs 4 --parallel --render --steps 16384 --out runs/rs-next
```

从头训练可省略 `--resume`。先训练接近目标的 PPO，再用同型号 checkpoint 加 `--servo-feedback` 续训，会在该型号的动力学模型上校准并训练末端精调层。带精调层的训练会在输出目录生成 `policy.zip` 和 `b601_dm.pt` 或 `b601_rs.pt`。SDK 默认加载包内对应型号的策略，自训策略可通过 `PolicyIK(actor_path=..., config_path=...)` 加载。

运行 `.venv/bin/python -m rebot_policyik.evaluate --config rebotarm_dm.yaml --episodes 32 --tolerance .001` 可评估包内 DM checkpoint，RS 使用 `rebotarm_rs.yaml`。本版 DM 累计训练 278,528 步。用两款各自的标称起点和随机目标（种子 10000–10031）评估，RS 和 DM 都在 32/32 个回合最后连续 30 个控制周期内保持了 1 mm 位置精度，仿真接触次数均为零。

复现 DM 训练可从空目录开始，先用 `--envs 4 --steps 262144 --out runs/dm-approach` 训练基础 PPO，再用 `--resume runs/dm-approach/policy.zip --servo-feedback --envs 4 --steps 16384 --out runs/dm-fine` 训练精调层。两步均使用 `.venv/bin/python -m rebot_policyik.train --config rebotarm_dm.yaml`。

两款真机共用同一个命令：

```bash
.venv-hardware/bin/python examples/10_policyIK_pose.py
```

**位姿控制回零**会检查停放位与整条路径。DM 目标为 `[0, -1, -1, 0, 0, 0]°`，逐轴误差在 ±5° 内且低速连续稳定 0.2 秒后失能。RS 目标为六轴 0°，以零位指令发完后的六轴新反馈确认，逐轴误差上限为 1°。[RS 配置](../config/rebotarm_rs.yaml) · [DM 配置](../config/rebotarm_dm.yaml)

DM 可以先运行只读影子预检，采集实际编码器数据并在模拟电机中预演向上 5 mm。预检报告记录所选型号。

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow --config rebotarm_dm.yaml --output "runs/dm-shadow-$(date +%Y%m%d-%H%M%S).json"
```

## 快速开始

已有工程使用 Seeed 官方示例 7 控制 B601-RS 的六个关节？直接看[从 Seeed 示例 7 切换到 PolicyIK](#从-seeed-示例-7-切换到-policyik)。

在 Linux x86-64 上安装 uv 后，从仓库根目录创建 Python 3.12 仿真环境。预训练权重随仓库提供，可以直接运行交互仿真。

```bash
git clone https://github.com/LAN-GER/Rebot-PolicyIK.git
cd Rebot-PolicyIK
uv sync --frozen --python 3.12
uv run --frozen python -m rebot_policyik.sim_xyz
```

- 在同一窗口观看四台机械臂并行训练，见[边训练边看](#边训练边看)。
- 在仿真里并排比较官方 IK 和混合控制，见[实时对比](#同窗口对比-seeed-官方纯位置-ik-与-policyik)。
- 在真机上连续输入 XYZ 或 XYZ + RPY，见[安装 SDK](#用-python-调用-policyik-控制-rs-和-dm)和[位姿交互示例](#在真机上输入末端位姿)。

### 真机交互行为

`examples/10_policyIK_pose.py` 输入三个数时保持当前末端姿态，输入六个数时采用指定姿态。只关心位置、允许夹爪自由转向时，运行 `examples/policyik_xyz.py`。同一个 XYZ 在两种姿态要求下可能得到不同的规划结果。

- **目标被拒绝**：例如固定姿态下找不到无碰撞终点，终端输出原因，继续发送上一条保持指令，可以直接输入新目标。
- **运动途中超时或出错**：控制器取消目标，在可验证的位置保持，终端继续等待输入。已走过的路段不会自动反向执行。
- **退出**　输入 `q` 后规划回零。六轴编码器全部进入 `home_deg` 的逐轴容差且低速稳定后失能。回零受阻时，只要仍能保持，终端允许重试。
- **反馈有效期**　每轴反馈沿用相同序号首次采样的时间戳。最大年龄约为 RS 66.7 ms、DM 133.3 ms。反馈过期会触发故障保护。
- **驱动或通信故障**：如果无法验证或维持位置，控制循环报告故障并尝试失能。

## 在仿真窗口里输入位置

在图形桌面的终端里运行下列命令。仿真从当前六轴关节姿态运行 OMPL 2.0.1 的 RRT-Connect，接近目标后由项目自带的 PolicyIK 权重做末端精调。启动时会显示夹爪中心坐标并等待输入。绿色圆点表示目标，红色圆点表示夹爪中心。

```bash
.venv/bin/python -m rebot_policyik.sim_xyz
```

在同一个终端输入基座系绝对 `X Y Z`，单位为米。例如先输入 `0.48 -0.04 0.38` 并回车，看到“已到位”后再输入 `0.46 0.03 0.36`。等待输入期间仿真继续运行并保持位置。输入 `q` 并回车，模拟机械臂到达所选型号的停放位后关闭窗口。

下图并排回放 RS 和 DM 的仿真。到达第一个目标后，两款机械臂依次移向 `0.32 0.30 0.56` 和 `0.38 -0.28 0.24`，最后回到停放位。动图中红点表示目标，白线记录末端轨迹。

![RS 和 DM 在 MuJoCo 中依次到达三个 XYZ 目标并回到停放位](assets/sim-xyz.gif)

每次输入目标后，程序先用 MuJoCo 的 TCP 雅可比求解多组候选关节姿态，按关节行程和限位余量选取终点。RRT-Connect 在六轴关节空间搜索完整路径，再删去可安全直连的中间路点。规划器用当前夹爪开度、机械臂碰撞网格和地面检查路径，沿边采样的关节空间步长不超过 0.5°，每个碰撞几何体增加 0.75 mm 的搜索余量。仅 RS 的 Link2 和 Link5 之间按 0.5 mm 判定。检测范围遵循 MJCF 的碰撞过滤和排除对。场景之外的实物需要先建模。[OMPL 状态与路径检查](https://ompl.kavrakilab.org/stateValidation.html)

伺服按已检查的路点运动，末段在距目标约 3 mm 处减速，让 PolicyIK 闭环精调。规划和精调的每条关节指令都会在独立的动力学状态中提前跑一个控制周期，逐个物理子步检查限位和接触。精调偏离局部范围或停滞时，允许再规划一次、更靠近目标后交接。到位并稳定后保持关节位置。规划或复查失败会在终端显示原因，等待下一个坐标。单臂窗口输入 `q` 时，回零也使用 RRT-Connect。真机 SDK 共用 RRT-Connect 规划器，并根据编码器反馈逐步复查实际下发的关节参考。

`0 0 0.3` 会在工作空间检查处被拒绝，同一高度可试 `0.20 0 0.30`。要看需要中间路点的实例，可在双臂对比窗口依次输入 `-0.169 -0.311 0.072` 和 `-0.258 0.106 0.046`。[绕行实测记录](../runs/rrt-connect/detour.json)

## 从 Seeed 示例 7 切换到 PolicyIK

1. **在原工程的 Python 环境里安装一次。** 激活平时运行 Seeed 工程的虚拟环境，执行下面的命令。路径指向本机的 PolicyIK 仓库，换机器时改成实际路径。如果原工程已经使用本项目装好 SDK 0.6.0 的 `.venv-hardware/bin/python`，直接从第 2 步开始。

   ```bash
   python -m pip install -e /home/lan/code/rebot-PolicyIK/rebot_policyik_sdk
   ```

2. **在原工程的示例 7 控制脚本里改导入名。** 用编辑器的当前文件替换（`Ctrl+H`），把导入行中的 `reBotArm_control_py` 换成 `rebot_policyik_sdk`。`RebotArm` 和 `RebotArmEndPose` 两处都要换；原来用到 `joint_to_pose` 时也换同一前缀。如果导入分散在多个文件，只改这条六轴 IK 调用链上的对应导入行。

   ```diff
   -from reBotArm_control_py.actuator import RebotArm
   -from reBotArm_control_py.controllers import RebotArmEndPose
   +from rebot_policyik_sdk.actuator import RebotArm
   +from rebot_policyik_sdk.controllers import RebotArmEndPose
   ```

**然后照常运行原工程的启动命令。** 原来的 `ctrl.start()`、`ctrl.move_to_ik(...)` 和 `ctrl.end()` 可以原样使用，运动由 RRT-Connect 规划路径，PolicyIK 负责末端精调。[本项目的位姿示例 10](../examples/10_policyIK_pose.py)

`RebotArmEndPose.move_to_ik(x, y, z, roll=0, pitch=0, yaw=0)` 使用基座系位姿。交互示例只输入 XYZ 时会读取当前 RPY 并显式传入。成功返回 `True`，超时或可恢复的拒绝返回 `False`，原因见 `ctrl.last_error`。驱动和回零故障继续以异常报告。正常退出执行规划回零并确认到位后失能。自行集成时需处理 `HomeHoldingError`：回零受阻时保持有力，排除障碍后可再次调用 `ctrl.end()`。项目自带的交互示例已接入重试提示。原有 `PolicyIK.move_to_ik(x,y,z)` 保留自由姿态的纯位置语义。

兼容范围为示例 7 的六轴位姿控制，RS 与 DM 均统一使用 MIT 模式。夹爪电机由其他应用控制，`arm.has_gripper` 为 `False`。示例 8 的轨迹接口和其他驱动模式不在此兼容层内。状态从同一个控制循环读取，位置、速度、力矩分别使用 rad、rad/s、N·m；缺失的力矩以 NaN 表示。[官方示例 7](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/example/7_arm_ik_control.py)

## 用 Python 调用 PolicyIK 控制 RS 和 DM

`PolicyIK` 提供与 Seeed 示例相似的启停和目标接口，包内附本项目的六轴 PPO 权重。目标是基座坐标系下夹爪中心的绝对 XYZ，单位为米。SDK 从实测六轴姿态规划至目标附近，再以约 30 Hz 运行 PolicyIK 做末端精调。底层 RS 与 DM 均统一按所选配置发送带辨识动力学前馈的 MIT 指令。夹爪由原应用单独控制。[Seeed 官方 IK 示例](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/example/7_arm_ik_control.py)

移动和正常回零均在关节空间规划。执行每段时检查实测构型、上一参考、新参考和按测得速度外推一个控制周期的路径。模型包含底座、连杆、夹爪和基座坐标系地面，按仿真 MJCF 的碰撞过滤与装配排除对工作。SDK 用空载手指全开合行程的凸包处理独立控制的夹爪。外部障碍、工件和加装工具需现场留净空。路径沿边按至多 0.5° 的关节空间距离采样，每个碰撞几何体增加 0.75 mm 的搜索余量。RS 的 Link2 和 Link5 分别用 110 和 25 个凸包。规划器和伺服检查都只对这两条连杆之间的接触使用 `rs_link2_link5_margin`（0.5 mm）。真机定位误差由编码器估计。

真机 SDK 0.6.0 自带六轴配置、运动学和动力学 URDF、碰撞模型及 PPO 权重。MotorBridge 提供 RS SocketCAN 和 DM 串口电机驱动，Pinocchio 计算正运动学、重力补偿和逆动力学前馈。可在本仓库根目录用独立的 Python 3.10 环境安装。

```bash
python3.10 -m venv .venv-hardware
.venv-hardware/bin/python -m pip install -e ./rebot_policyik_sdk
```

**基础真机参数**按型号保存在 YAML 中。`channel` 为 SocketCAN 接口或 DM 串口路径，`rate` 为 MIT 发送频率（RS 默认 250 Hz，DM 默认 200 Hz），`joints` 按 J1–J6 列出电机型号、ID 和各轴 MIT 增益。路径和末端精调反馈均为 100 Hz，精调修正按 30 Hz 更新，每拍发送前用五次曲线平滑叠加。示例 9–14、纯位置示例和影子预检均支持 `--config 文件路径`，Python 接口使用 `PolicyIK(config_path=...)`。配置中的相对路径从声明它的 YAML 所在目录解析。[RS 配置](../config/rebotarm_rs.yaml) · [DM 配置](../config/rebotarm_dm.yaml)

```python
from rebot_policyik_sdk import MotionRejected, PolicyIK

# 在六轴由本程序独占且机械臂有支撑时运行。
with PolicyIK() as arm:
    x, y, z = arm.get_position()
    for dz in (0.005, 0.0):
        try:
            reached = arm.move_to_ik(x, y, z + dz, timeout=15)
        except MotionRejected as exc:
            print(f"目标未完成，保持位置。{exc}")
            continue
        print("已到位" if reached else "超时，保持位置", arm.get_position())
# 正常离开 with 会请求回零并失能。
```

- `start()` 打开所选型号的通道，读取六轴实测角并初始化保持参考。RS 的 J2、J3 默认分别容许零位反馈低至 −0.2° 和 −2°。用 `PolicyIK(j2_zero_tolerance_deg=0.10, j3_zero_tolerance_deg=2.0)` 可为本次会话分别选择 −0.10° 和 −2° 的反馈下限。J3 在 0° 到 +2° 之间的读数按实际角度处理。两轴的负反馈在所选容差内时，首次 MIT 位置参考取 0°。后续位置指令同样受训练模型与 Seeed URDF 的共同限位约束，末端位置和重力前馈使用原始反馈角度。进入 `with` 会调用此方法。连接期间应由本程序独占六轴控制权。
- 启动时先读取六轴实测角并校验保持路径，再切换到 MIT 模式并依次使能。每轴确认使能后，重新采集六轴位置、核对保持参考并向已使能的轴发送保持指令。RS 用并行寄存器读取，DM 请求新鲜的六轴状态帧。六轴均取得接管后的实时反馈，`start()` 才返回。
- `move_to_ik(x, y, z, *, tolerance=0.001, timeout=15.0)` 阻塞等待，超时包含求解、规划与实际运动。每段按速度上限运行，长距离换点可显式指定更长的 `timeout`。规划在调用方线程运行，电机线程继续发送保持参考。目标被拒绝时继续发送原保持指令。运动中出错时取消当前目标，转为经检查的位置保持并抛出 `MotionRejected`。两个交互示例会显示原因并等待下一次输入。编码器估算的末端位置进入容差后保持参考，持续判稳 0.20 秒后返回 `True`。超时后保持位置并返回 `False`。到位误差由编码器和官方正运动学估计。调用者负责选择可达目标并保证运动空间净空。当前策略跟踪 XYZ，末端方向自由。
- `get_position()` 返回最新有效反馈对应的 `(x, y, z)`。反馈超时、关节越界、驱动或发送故障会中止控制并报告异常。
- 位姿控制调用 `end()` 或正常离开 `with` 时，从六轴实测角沿经 RRT-Connect 检查的路径回到 `home_deg`。五次最小跃度曲线的段时长由行程、速度和加速度上限决定。`PolicyIK` 的回零速度上限由 `max_home_speed` 独立指定，默认 0.05 rad/s。RS 回零速度最高 45°/s。六轴零位指令全部写入后，最多等 0.5 秒确认六轴均有新反馈。每轴误差上限取 1° 和 `home_tolerance_deg` 中较小的值，每轴速度上限为 0.05 rad/s。DM 在最终参考下发后最多等待 3 秒，各轴在配置容差内且速度不超过 0.05 rad/s，连续保持 0.2 秒后确认回零并失能。[Seeed 官方 safe_home 实现](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/reBotArm_control_py/controllers/rebotarm_endpose_controller.py#L175-L227)
- `end(home=False)` 可直接失能。在示例按下 Ctrl+C 时会请求回零。普通 Python 异常传出已启动的 `with` 块时，SDK 尝试保持并抛出 `PositionHoldingError`。此时伺服线程仍在运行，终端显示原始错误，等待操作者输入 `q` 回零或在支撑好后输入 `disable`。自行集成时，在 `with` 外捕获该异常并保留控制器供人工处理。如果业务代码在 `finally` 里显式调用 `end()`，该调用仍会请求回零。回程无路、被拒或超时且可验证保持时，SDK 抛出 `HomeHoldingError`，继续发送经检查的保持指令和重力补偿，拒绝新运动。排除障碍后调用 `arm.end()` 重试，支撑好后可显式调用 `arm.end(home=False)` 手动失能。硬件急停、驱动故障、反馈或发送中断、无可验证保持姿态时无法保证回零；软件停止运动并尽力关闭驱动。
- `PolicyIK(actor_path=..., max_joint_speed=...)` 可替换同格式模型或设置关节参考速度上限。默认使用包内 TorchScript 模型及每轴 0.05 rad/s。

从项目根目录启动[连续位置控制示例](../examples/policyik_xyz.py)。它会显示当前夹爪中心的 XYZ，并保持姿态等待输入。

```bash
.venv-hardware/bin/python examples/policyik_xyz.py
```

启动后终端显示 `RRT-Connect + PolicyIK`。每行输入三个用空格分隔的基座系绝对坐标，单位为米。到位后机械臂保持位置，可继续输入下一组坐标。超时会报告原因并保持当前位置，继续等待输入。加 `--details` 可查看详细诊断，SDK 调用者可通过 `diagnostics=report` 取得完整数据。可在启动命令末尾加三个坐标作为首个目标，也可加 `--up-5mm` 先从当前位置上移 5 mm。两种方式到位后都进入同一个输入提示。

确认回零路径畅通、停放位有支撑后，输入 `q` 并回车，六轴将回到所选配置的停放位再失能。Ctrl+D 和 Ctrl+C 也会请求回零。空行继续等待。

### DM 折叠启动与间距诊断

[DM 配置](../config/rebotarm_dm.yaml)中的 `j2_positive_zero_tolerance_deg: 2.0` 和 `j3_positive_zero_tolerance_deg: 3.0` 只放宽正向零位反馈。两轴的位置指令上限仍为 0°。影子预检在 `tolerated_zero_readings` 中记录容差内的读数。

DM 位姿控制在 J3 实测角位于 `[-3°, +3°]` 时，先检查 `min(J3 实测角, -1°)` 对应的保持目标。如果该目标未通过检查，控制器会在模型中以 0.5° 为步长向负方向再试最多 2°，起抬目标与实测角的总差值不超过 4°。控制器在使能前验证整段起抬路径，只允许解除启动时已有的 `link2 ↔ link4` 和 `link2 ↔ link5` 接触。每对分离后立即恢复该对的检查。模型为每个碰撞体预留 0.75 毫米，两连杆即使有正间距，也可能因不足 1.5 毫米触发检查。

六轴使能后，J3 实测角须连续 100 毫秒保持在 `-0.5°` 或以下且保持路径通过完整碰撞检查，才进入正常控制。等待超过 2 秒会中止启动并尝试失能。[DM 接管实现](../rebot_policyik_sdk/controller.py)

[停放姿态回归测试](../tests/test_sdk_dm.py)复现了 J3 为 −1.016°、J4 为 +2.328° 的编码器读数。此时 `link2 ↔ link5` 模型间距为 1.130 毫米，若将 J3 拉回 −1°，间距会减至 1.081 毫米。控制器选取 −1.516°，并在接管前检查整条路径。报错中 `0 < gap < margin` 表示模型间距不足，`gap ≤ 0` 表示模型接触或重叠。

以下两条命令均不会连接电机。第一条用模拟电机验证折叠接管。第二条从预设姿态检查示例 12 的轨迹，不读取当前机械臂的编码器。

```bash
.venv-hardware/bin/python -m unittest discover -s tests -p test_sdk_dm.py -k folded -v
.venv-hardware/bin/python examples/12_tcp_point_orbit.py --config rebotarm_dm.yaml --check-only
```

### 动力学配置和增益

RS 与 DM 的辨识 URDF（[RS 辨识 URDF](../config/rs_calibration/ReBot_Arm_RS_identified.urdf) / [DM 辨识 URDF](../config/dm_calibration/reBot-DevArm_identified.urdf)）由上游动力学参数辨识仓库 [Parameter-Identification](https://github.com/hopcan/Parameter-Identification) 辨识完成后导出。示例 13 将单机齿槽标定系数直接写入该 URDF 的 `<torque_ripple>` 标签，首次写回时会在原文件旁生成 `.bak` 备份（Git 自动忽略）。下文的真机测试数据对应各次试验当时的标定参数。

- **RS**　[RS 配置](../config/rebotarm_rs.yaml)统一通过 `calibration_dir: rs_calibration` 加载单一辨识 URDF（内嵌辨识质心/惯量、`<dynamics friction>` 摩擦参数与 `<torque_ripple>` 齿槽参数），并直接配置 MIT 增益与 `friction_scale`、`ki_scale`、`ripple_scale`。示例 10 默认通过 `config/rebotarm.yaml` 选择此配置，`--check-only` 会打印实际文件和解析后的模式，然后离线退出。完整的更新步骤见[快速使用](../README.md#动力学配置与辨识文件)。[RS 配置](../config/rebotarm_rs.yaml) · [辨识 URDF](../config/rs_calibration/ReBot_Arm_RS_identified.urdf)
- **DM**　使用 `arm_control_mode: mit` 和 `rate: 200`，从 `calibration_dir: dm_calibration` 加载单一辨识 URDF。质心、惯量、`<dynamics friction>` 摩擦参数与 `<torque_ripple>` 齿槽参数来自该 URDF。启动时先设置 MIT 模式再使能，运行时按控制阶段叠加重力、速度、摩擦、齿槽前馈和主机侧补充阻尼。[DM 配置](../config/rebotarm_dm.yaml) · [辨识 URDF](../config/dm_calibration/reBot-DevArm_identified.urdf)
- **增益**　RS 和 DM 的 MIT 增益均直接在各自配置的 `joints` 中设置（自定义外层包装配置仍可用 `tracking_gains.kp/kd` 覆盖）。示例 9 的柔顺增益在 `gravity_compensation` 中调整。

随仓库提供的 RS 配置使用 `friction_scale: [0.50, 0.60, 0.85, 0.90, 0.45, 0.40]`、`ki_scale: 0.2`、`ripple_scale: [[0.75, 0.60], 0.70, 0.75, [1.00, 0.65], [1.00, 0.30], [0.60, 0.95]]` 与 `ripple_lead_s: [0.0040, 0.0020, 0.0050, 0.0040, 0.0045, 0.0045]`，`rs_tracking: auto` 读取当前辨识文件后解析为 `full_dynamic_ripple`。DM 的 `friction_scale` 按 J1–J6 为 `[0.90, 0.60, 0.90, 0.50, 0.65, 0.75]`，`ripple_scale` 为 `1.0`。[RS 配置](../config/rebotarm_rs.yaml) · [DM 配置](../config/rebotarm_dm.yaml)

两款机械臂共用 [dynamics.py](../rebot_policyik_sdk/dynamics.py)。手动拖动时，`pin.computeGeneralizedGravity` 根据实测关节角计算重力力矩。平滑跟踪时，`pin.rnea` 用参考角度、速度和加速度一次计算刚体力矩。若重力补偿使用实测角度，则保留参考轨迹的惯性和速度项，用 `g(q_meas) + (RNEA(q_ref, v_ref, a_ref) - g(q_ref))` 替换重力项。摩擦、齿槽和积分补偿由 SDK 单独计算。

RS 的 `rs_tracking: auto` 根据辨识 URDF 中的 `<torque_ripple>` 标签选择模式：纯物理辨识 URDF 使用 `full_dynamic`（Pinocchio RNEA + URDF 摩擦前馈 + 外环积分），包含 `<torque_ripple>` 谐波系数时使用 `full_dynamic_ripple`（支持每轴多个 `<harmonic order="..." cos_nm="..." sin_nm="..."/>`）。本机偏置和谐波适用于辨识时的机械臂及编码器零位，可用 [13_ripple_calibrate.py](../examples/13_ripple_calibrate.py) 按单机现场快速标定并直接写回 URDF。配置同时提供 `friction_scale`（摩擦前馈缩放，支持标量或 6 轴数组）、`ki_scale`（外环积分缩放）和 `ripple_scale`（齿槽前馈缩放，支持标量或 6 轴数组）；若只需使用物理参数，可显式设置 `rs_tracking: full_dynamic` 或 `ripple_scale: 0.0`。同一目录留多份 URDF、缺失 URDF 或配置缺少 `calibration_dir` 时，加载会报错。

RS 全动力学跟踪在 **250 Hz 固定相位 MIT 发送循环**中运行（路径阶段上层反馈为 100 Hz，反馈新鲜时发送拍优先于反馈读取执行）：重力、惯量与摩擦前馈基于连续轨迹参考 `q_ref`、`v_ref`、`a_ref` 计算，**高阶齿槽前馈则单独按每轴实测角 + 平滑参考速度的时间外推 `q_rotor = q_meas + v_ref * clip(now - axis_stamps, 0, 0.02)` 锁相计算**；外环积分按反馈周期更新，带死区、低速门控与换向快速泄放。DM 在 **200 Hz 固定相位、发送拍优先 MIT 循环**（与 100 Hz 路径反馈严格 2:1 锁相）中发送位置参考、平滑样条速度前馈、MIT 增益以及 RNEA 刚体力矩、分轴 `tanh(v / 0.04)` 摩擦前馈与 `<torque_ripple>` 齿槽前馈，并对配置中超过达妙协议硬件上限（`5.0 Nm·s/rad`）的阻尼叠加主机侧零延迟粘性阻尼及轻量限幅积分 `DM_KI`。[DM 配置](../config/rebotarm_dm.yaml) · [DM 辨识目录](../config/dm_calibration/)

### 在真机上输入末端位姿

从项目根目录启动 PolicyIK 位姿示例。默认由选型配置选择 RS，单次切换 DM 时传入 `--config rebotarm_dm.yaml`。加 `--check-only` 可离线加载模型、策略和辨识文件，并打印解析后的模式和频率。

```bash
.venv-hardware/bin/python examples/10_policyIK_pose.py
.venv-hardware/bin/python examples/10_policyIK_pose.py --config rebotarm_dm.yaml --check-only
```

运行中单帧跟踪误差超过 0.04 rad 不触发失能。控制器根据编码器反馈限制新参考沿误差增大方向的推进量，落后时减速或等待追上。逐轴使能时仍核对接管姿态。

真机 SDK 将最后路点规划到距目标约四分之一位置容差处（上限 0.3 mm），在默认 1 mm 容差下约为 0.25 mm。分阶段精调等待最后一段规划轨迹结束、各轴编码器与最后路点的偏差不超过 **2°** 且满足低速稳定条件。RS 和 DM 位姿控制也可在减速期间开始融合。

最后路点交接使用六轴编码器位置差分，各轴速度上限为 4°/s。最终到位判定要求各轴参考与反馈偏差在 2° 以内，固定指令下连续 0.20 秒反馈新鲜、实测末端在目标容差内（位姿指令默认 1 mm、1°），且各轴编码器位置跨度不超过 0.10°。驱动帧速度保留在诊断输出中。退出回零继续使用独立的关节零位和静止判定。

位姿目标超时后，终端显示保持状态、执行阶段、耗时和末端误差。示例 10 默认到位后只确认保持状态，输入 `end_state` 可查看实时位姿。加 `--details` 可在同一行查看耗时、位置和姿态误差、PPO 总次数及其中的融合次数。加 `--verbose` 可查看完整配置、实测位姿和逐轴诊断。

沿规划路径运动和回零时，每次 MIT 发送都重算五次曲线上的位置参考，并用最近有效的六轴反馈复查限位和碰撞。RS 与 DM 的默认发送频率分别为 250 Hz 和 200 Hz，路径、精调和回零反馈均为 100 Hz，精调修正按 30 Hz 更新。发送延迟或关节跟踪滞后时，参考推进相应放慢。

`PolicyIK.start()` 在启用伺服线程前执行引用计数的 `gc.collect(); gc.freeze()`，并在 `_finish()` / `atexit` 时解冻，避免运行期间 Gen-2 Python 垃圾回收触发 50–180 ms GIL 停顿导致 CAN 反馈超时。

#### 使用辨识参数的 MuJoCo 仿真

在仓库根目录单独运行以下命令，无需连接机械臂。每条命令从配置的回零角出发，保持初始姿态，依次运行分阶段控制和连续融合，默认目标为 `0.3 0.3 0.3` 米。

```bash
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --xyz 0.3 0.3 0.3
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --payload-kg 0.1
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml --payload-kg 0.1
.venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml
```

两款机械臂各带 100 g 仿真负载，保持初始姿态移向 `0.3 0.3 0.3`。左侧在路径结束后按需精调，右侧允许在减速时开始精调。本次 DM 两侧都直接到位，均耗时 3.35 秒。

![RS 和 DM 带载位姿控制的分阶段与连续融合对比](assets/sim-pose.gif)

`sim_pose` 和带硬件配置的 `sdk_shadow_plant.Plant` 使用同一动力学模型。MuJoCo 保留原有碰撞几何和电机力矩限制，六轴质量、质心、惯量、关节摩擦、阻尼与多谐波齿槽力矩均直接来自 `calibration_dir` 下的单一辨识 URDF。RS 夹爪固定在仿真原有开度，已计入腕部的质量不会重复叠加。模型按实际仿真角度和速度计算负载，独立于控制器的前馈比例。物理步长不超过 1 毫秒。训练环境和 SDK 路径碰撞模型保持原样。

`--payload-kg` 在 TCP 附加球形惯量（半径 20 mm），控制器不预知这部分质量，也不增加碰撞几何。每行 JSON 的 `reference_restarts` 统计基础轨迹结束后六轴速度指令同时归零又重新非零的次数。另有仿真关节速度峰值、速度指令与前馈力矩最大单拍变化、到位时间及误差。时间从轨迹开始计算。仿真采用固定周期和理想反馈，未复现实际总线抖动、编码器量化、齿隙或温漂。

#### Pinocchio 前馈验证

以 [`0d6402e`](https://github.com/LAN-GER/Rebot-PolicyIK/commit/0d6402e592d55881baca26aa227691b9e505582d) 为基线，使用相同的辨识 URDF 和随附 PPO 权重，对照 SDK 直接调用 Pinocchio 前后的结果。测试使用 Pinocchio 3.9.0 和 MuJoCo 3.8.1，全程离线。

**力矩对照**　用随机种子 `91000` 为每款机械臂生成 1000 组关节状态，分别检查重力、参考轨迹和混合状态下的力矩。六轴最大绝对差为 RS `1.11 × 10⁻¹⁶ N·m`、DM `2.22 × 10⁻¹⁶ N·m`。

**闭环仿真**　从停放位保持初始姿态移向 `0.3 0.3 0.3` m。每种负载分别运行分阶段和融合控制。下表列出两种模式中较大的到位误差。替换前后，全部 12 组的到位时间、误差、重启次数及其他指标在仿真报告精度下均一致。[逐项对照 CSV](pinocchio-comparison.csv)

| 型号 | 负载 (g) | 分阶段 (s) | 融合 (s) | 最大位置误差 (mm) | 最大姿态误差 (°) |
| --- | ---: | ---: | ---: | ---: | ---: |
| RS | 0 | 3.780 | 3.712 | 0.2363 | 0.0290 |
| RS | 100 | 3.920 | 3.772 | 0.2171 | 0.0420 |
| RS | 150 | 3.992 | 3.880 | 0.2632 | 0.0465 |
| DM | 0 | 3.350 | 3.350 | 0.2279 | 0.0652 |
| DM | 100 | 3.350 | 3.350 | 0.9438 | 0.1680 |
| DM | 250 | 3.870 | 3.780 | 0.7304 | 0.1908 |

复跑当前实现时，在仓库根目录执行以下命令。每个负载输出两行 JSON，先分阶段、后融合。

```bash
for kg in 0 0.10 0.15; do
  .venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_rs.yaml --payload-kg "$kg"
done
for kg in 0 0.10 0.25; do
  .venv-hardware/bin/python -m rebot_policyik.sim_pose --config rebotarm_dm.yaml --payload-kg "$kg"
done
```

#### RS 和 DM 位姿连续融合

示例 10 即使只输入 XYZ，也保持输入时的姿态。RS 和 DM 的 `move_to_pose` 默认在最后一段减速的最后 400 毫秒内尝试融合。实测与规划位姿都须进入 6 mm 局部范围，旋转误差按 0.1 m/rad 换算。路径没有因跟踪滞后降速，规划与实测轴速均不超过 4°/s，实测角与当前参考及末路点的偏差均不超过 2°。首次修正要求位置或姿态跟踪残差持续超过阈值至少一个 30 Hz 周期。通常阈值为容差的 1.5 倍。最后 250 毫秒内，峰值轴速不超过 2°/s 时降至 1.15 倍。最后 100 毫秒内，峰值轴速不超过 1°/s 时降至 1 倍。已在目标容差内时不启动融合。

控制器用未叠加修正的当前规划位姿加上末路点与目标之间的偏差，得到随轨迹移动的目标。六维 PPO 只修正实测位姿相对该目标的残差。修正权重从 6 mm 到 1 mm 按五次函数增大，并限制每拍变化和前 250 毫秒的增幅。考虑到机械臂仍在跟随轨迹，路径执行期间，RS 和 DM 均按 0.6 秒响应时间限制新增修正。路径与修正的位置、速度、加速度同时叠加，修正只使用路径剩余的速度和加速度额度。每拍检查合成参考的提前量、局部范围、限位、碰撞和速度外推。路径结束时沿用未完成的曲线、PPO 历史和推理时钟，跳过固定等待。

未触发融合且路径结束后仍需精调时，RS 和 DM 均采用 150 毫秒渐入和 300 毫秒响应时间。回零和连续样条不参与融合。示例 10 加 `--no-pose-blend` 或在 SDK 中设置 `PolicyIK(..., pose_blend=False)` 可关闭提前融合。

示例 10 用 `--verbose` 查看轨迹结束前实际加入的修正次数 `blend_updates` 和首次加入时的名义剩余时间 `blend_lead_ms`。总推理次数 `policy_evaluations` 包含融合期间的推理。诊断阶段 `blend` 表示轨迹和修正同时执行。

每次修正使用一段 100 毫秒的五次位移曲线，起止速度和加速度均为零。新曲线叠加到未完成的曲线上，每轴修正量的合成加速度限制在 30°/s² 内。控制器检查合成目标和每拍指令。已开始微调时，实测位置和姿态误差都降到各自容差的 70% 以内，或连续处于原容差内满 200 毫秒，就停止追加修正。已有曲线结束后，再开始原有的 200 毫秒静止判定。误差在 70% 到 100% 之间波动不会重新触发微调。规划路径已直接到位时跳过微调。

实际进入精调时，`diagnostics["fine_handoff"]` 会记录本次运动中首次精调发送前后各最多 0.5 秒的数据，包括相对时间、六轴参考角和实测角、参考速度、指令力矩及 DM 可单独获取的摩擦前馈和附加阻尼项。未进入精调的点到点运动使用 `diagnostics["path_tail"]` 保留最后 0.5 秒，以最后一拍为时间零点。示例 10 加 `--verbose` 可查看最大单拍速度和力矩指令变化、力矩变化最大的关节和阶段，以及这段时间的最大发送间隔。

SDK 0.4.12 在运动中按每帧编码器反馈调整路径推进速度。关节跟不上时，将剩余可用的参考提前量分摊到后续发送周期，减少在同一反馈周期内先走后停。末端精调根据当前位姿残差和雅可比估算每次修正造成的平移与旋转，限制参考累积速度。示例 10 加 `--verbose` 可查看路径跟踪降速的周期数和发送间隔最大值。

位姿示例默认每轴路径上限为 **40°/s**，精调上限为 **5°/s**，回零上限为 **45°/s**。`--max-joint-speed-deg-s 5` 将路径和精调限制在 5°/s，回零仍采用独立的 45°/s 上限。直接调用 SDK 时可用 `PolicyIK(max_joint_speed=math.radians(40), max_fine_speed=math.radians(5), max_home_speed=math.radians(45))` 配置相同的默认速度。

输入 `x y z roll pitch yaw`，位置是基座坐标系中的米，姿态是弧度，采用 Seeed 的 RPY 约定。输入 `x y z` 时，目标姿态取输入时的实测 RPY。加 `lin` 前缀（`lin x y z [roll pitch yaw]`）走带碰撞校验的笛卡尔直线轨迹（SDK 对应 `arm.move_linear_pose(...)` / `ctrl.move_linear_pose(...)`）。RS 的控制点为 `gripper_end`，DM 的控制点为 `end_link`。输入 `state` 查看六个关节角，`end_state` 查看当前 XYZ 和 RPY。可复制当前的六个数作为第一次输入；到位后保持，等待下一目标。

SDK 接口为 `arm.move_to_pose(x, y, z, roll=0., pitch=0., yaw=0., timeout=15.)` 与 `arm.move_linear_pose(x, y, z, roll=None, pitch=None, yaw=None, *, speed=None, step_m=0.005, step_rad=2°, tolerance=0.001, timeout=15., refine=True)`。常规点到点规划优先检测直线无碰撞快速路径，阻挡时回退到 RRT-Connect，并对多段绕障路径做碰撞校验的 C2 样条平滑；六维位姿精调和纯位置精调各自调用独立的 PPO 策略。默认要求位置误差不超过 1 mm、旋转误差不超过 1°。到位确认使用上文的编码器位置窗口。示例给每个目标 60 秒，可用 `--timeout` 设置。输入 `q`、`quit`、`exit`，或在交互时按 Ctrl+D 或 Ctrl+C，都会执行安全回零。仅在成功回零并失能后打印完成。回零受阻且六轴可保持时，终端持续保持有力，输入 `q` 重试回零；支撑好后可输入 `disable` 手动失能。

离线接口测试使用内存电机，可在 CAN 断开时执行。

```bash
.venv-hardware/bin/python -m unittest discover -s tests -v
```

安装了 `mujoco==3.8.1` 的测试环境还会通过同一公开接口执行两个连续 XYZ 目标的物理仿真。

## 技术路线与真机优化记录

本节记录本项目面向 **B601-RS（RobStride MIT 模式）** 与 **B601-DM（达妙 MIT 模式）** 真机落地的完整控制技术路线、实机问题定位与量化验证结果，供后续二次开发与参数移植参考。

### 1. 整体控制架构与双机型分工

| 模块 | B601-RS（RobStride RS-06 / RS-00） | B601-DM（达妙电机） |
| --- | --- | --- |
| 通信总线 | SocketCAN（`can0`，1 Mbps） | 串口桥（`/dev/ttyACM0`，921600 bps） |
| 常规位姿 / IK 控制 | **MIT 模式**（250 Hz 固定相位 + 发送拍优先） | **MIT 模式**（200 Hz 固定相位 + 发送拍优先，与 100 Hz 反馈 2:1 锁相） |
| 规划与连续轨迹 | RRT-Connect 避碰规划 + `ContinuousTrajectoryMotion`（C2 样条流） | 同左 |
| 末端精调（PolicyIK） | 30 Hz XYZ PPO / 6D PPO + **250 Hz 五次曲线叠加与前馈**（`stream_fine`） | 同左（200 Hz `stream_fine`） |
| 动力学与前馈 | 辨识 URDF RNEA 动力学 + `<dynamics friction>` / 积分整形 + **多谐波 `<torque_ripple>` 转子角锁相前馈** | 辨识 URDF RNEA 动力学 + **分轴 `<dynamics friction>` 摩擦前馈** + `<torque_ripple>` + 主机侧超 5.0 阻尼 + 轻积分 |
| 手动拖动（示例 9） | MIT 会话，纯重力补偿 + 低阻尼跟随（对齐 Seeed 体验） | 同左（统一 MIT 会话，直接加载 `config/dm_calibration/`） |
| 示例 10 回零 | 45°/s 上限，目标为六轴 `0°`，逐轴 ±1°、低速且反馈已更新 | 45°/s 上限，目标为 `[0, -1, -1, 0, 0, 0]°`，逐轴 ±5° 判稳 |

> **为什么 RS 坚持走 MIT 而不走电机内置 POS 模式？** 实机对比表明 RobStride 电机在 `POS_VEL` 模式下低速跟踪与平顺度明显劣于 MIT，因此 B601-RS 的技术路线明确锁定在 **MIT + 辨识动力学前馈 + 多谐波齿槽抑制**。

### 2. B601-RS 低速 MIT 平顺性优化技术路线（5 阶段演进）

围绕 RS 机械臂在低速（`15~25°/s`）下的末端抖动、动作顿挫和轨迹卡顿问题，采用“**遥测频谱定位 → 单点消因 → 实机复测**”的迭代路线，按物理贡献从大到小依次攻克了 5 个瓶颈：

#### 阶段 1：解决 1 Mbps CAN 总线拥塞与控制环调度丢步
- **现象与根因**：早期 500 Hz 发送频率下，6 轴往返共 6,000 帧扩展 CAN/秒（占用约 87% 1 Mbps 带宽），遥测显示 25%–32% 的采样点出现 `q_ref` 速度瞬间塌陷 40%–50%。
- **改进**：
  1. 将 RS `rate` 调整为 **250 Hz**（~43% CAN 负载），并在 [controller.py](../rebot_policyik_sdk/controller.py) 改用固定相位唤醒（`next_send += send_period`），将 `q_ref` 残差降低 4.2 倍至量化底噪；
  2. 将路径阶段反馈频率提高至 **100 Hz**（`PATH_FEEDBACK_DT = 0.01`），配合 `pace_from_feedback(q, period)` 与加速度上限 `MAX_JOINT_ACCEL = 1.4 rad/s²`；
  3. **发送拍优先调度（send-first）**：此前 100 Hz `_feedback_tick`（读 CAN + MuJoCo 碰撞检查 + Pinocchio 动力学，耗时 1.5–3.5 ms）排在 `_send_tick` 之前，每 10–12 ms 推迟一次发送拍并触发 `min(now - last_send, send_period)` 截断丢步（导致每段慢 ~15% 且报 `gap=8.0 ms`）。改为反馈新鲜（`< 33 ms`）时先发 MIT 指令、再用本拍余量做反馈处理，实测 `X×1` 从 `11.24 s → 9.90 s`（理论 `9.81 s`）、`Z×1` 从 `15.90 s → 13.99 s`（理论 `13.87 s`），**全程 0 次 `gap` 警告**。

#### 阶段 2：连续 C2 样条轨迹流与 PolicyIK 精调去顿感
- **现象与根因**：多路点逐段启停存在明显停顿；末端进入 30 Hz PolicyIK 精调时，因阶梯状参考更新与 6D 耦合修正产生肉眼可见的末端顿感与横移。
- **改进**：
  1. 新增 `JointTrajectorySegment`（均匀相位参数化 C2 三次样条，避免往复拐点曲率爆炸）、`ContinuousTrajectoryMotion` 及 `PolicyIK.follow_joint_trajectory()`；
  2. 在 [11_tcp_6axis_sweep.py](../examples/11_tcp_6axis_sweep.py)（六轴 TCP 连续往复）与 [12_tcp_point_orbit.py](../examples/12_tcp_point_orbit.py)（定点连续摆动与圆锥轨道）全面接入连续 C2 样条，起点锚定 `policy._policy.reference` 消除首点静差跳变；
  3. 当时采用 250 Hz 线性插值和速度前馈（`stream_fine`）配合六维 DLS 修正。当前实现见[位姿控制改动对比](#位姿控制改动对比)。

#### 阶段 3：辨识动力学、摩擦/积分整形与增益整定
- **现象与根因**：满额库仑摩擦前馈在低速零速换向区（`±3°/s`）会放大 `tanh` 粘滑，强积分在换向时产生滞后拉扯，且 J5 存在手腕走线阻力。
- **改进**：
  1. 在 [rebotarm_rs.yaml](../config/rebotarm_rs.yaml) 引入可调缩放系数：`friction_scale: 0.35`、`ki_scale: 0.2`、`ripple_scale: 1.0`；
  2. 在 [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) 为外环积分加入死区（`0.10°`）、低速门控及换向快速泄放（`INTEGRAL_REVERSE_DECAY = 8.0 /s`）；
  3. 按 6 轴负载特性整定 MIT 增益：`kp=[120, 170, 180, 100, 90, 75]`、`kd=[7.5, 15.0, 17.0, 6.8, 5.0, 2.8]`。

#### 阶段 4：单机多谐波齿槽脉动标定与前馈（`full_dynamic_ripple`）
- **现象与根因**：对 `15°/s` 遥测做空间阶次扫描，定位到低速微抖主要由电机+行星减速器磁齿槽主导——**RS-06（J1–J3，9:1 × 14 极对）为 `k=126` 及其倍频 `k=252`**，**RS-00（J4–J6，10:1）为 `k=140 / 240 / 280`**。
- **改进**：
  1. 编写单机标定工具 [13_ripple_calibrate.py](../examples/13_ripple_calibrate.py)：在安全无碰撞基准姿态 `[0, 45°, 60°, 0, 0, 0]°` 下对指定关节执行 `6°/s` 双向慢速扫动，自动完成多谐波联合最小二乘回归与正反向相位一致性校验，备份原文件并直接写入单一辨识 URDF（[ReBot_Arm_RS_identified.urdf](../config/rs_calibration/ReBot_Arm_RS_identified.urdf)）的 `<torque_ripple>` 标签；
  2. [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) 统一通过 `load_urdf_ripple` 加载多谐波 `<harmonic>` 叠加，将各轴齿槽速度脉动压低 **70%–90%**。

#### 阶段 5：转子角外推锁相前馈与负载工况微调
- **现象与根因**：全六轴标定后实测分析发现，`k=126` 单周期仅 `2.86°`、`k=240` 单周期仅 `1.50°`；用目标角 `q_ref` 算齿槽相位时，仅 `0.25°~0.44°` 的跟踪滞后就会导致 `45°~60°` 错相（J3 最大产生 `0.584 Nm` 错相误差，占满幅值 92%）。同时 J4 在水平工作姿态承受 `~1.9 Nm` 负载电流时，RS-00 定子槽 `k=240` 脉动略高于空载标定值。
- **改进**：
  1. 在 [controller.py](../rebot_policyik_sdk/controller.py) 中保持重力/惯量/摩擦用平滑 `q_ref`，但将齿槽前馈 `ripple_q` 改为**每轴实测角 + 平滑指令速度的时间外推** `q_rotor = q_meas + v_ref * clip(now - axis_stamps, 0, 0.02)`，零测速噪声、无 100 Hz 锯齿，把高阶齿槽相位牢牢锁在物理转子上；
  2. 结合 `X×1/Z×1` 实测 `kp·e` 残余将 J4 `k=240` 从 `0.079 Nm` 微调至负载工况 `0.117 Nm`。

#### 实机量化演进汇总（B601-RS，`15°/s` 超低速六轴 TCP 扫动 `X×1` / `Z×1`）

| 阶段 | 最大跟踪误差 | 发送间隔警告（`gap`） | `Z×1` 耗时（理论 `13.87 s`） | `1.5–10 Hz` 可见末端 3D 抖动 RMS（X / Z） | `1.5–10 Hz` 峰值（X / Z） |
| --- | --- | --- | --- | --- | --- |
| 6 轴齿槽标定后（`q_ref` 查表 + 反馈优先） | `0.34°` | `8.0 ms`（每段触发） | `15.65 s`（丢步 ~13%） | `0.128 mm` / `0.133 mm` | `0.458 mm` / `0.481 mm` |
| 转子角锁相 + 发送拍优先（`phaselock`） | `0.33°` | `6.2~6.4 ms` | `14.00 s`（误差 <1%） | `0.145 mm` / `0.104 mm` | `0.626 mm` / `0.347 mm` |
| + J4 负载 `k=240` 微调（最终定版） | **`0.22°`** | **0 次警告（`<6.0 ms`）** | **`13.99 s`（误差 <1%）** | **`0.140 mm` / `0.116 mm`** | **`0.389 mm` / `0.333 mm`** |

当前 `15°/s` 下的 `0.11~0.14 mm RMS` 已接近行星减速器齿隙与 RS-00 磁编码器非线性的物理下限；实际应用采用常规速度（`25~60°/s`）时，连杆惯量进一步滤波，运动会更加顺滑。

### 3. B601-DM MIT 控制与真机平顺性调优路线
1. **统一 MIT 模式与单 URDF 辨识体系**：[rebotarm_dm.yaml](../config/rebotarm_dm.yaml) 彻底移除 `POS_VEL`，统一使用 `arm_control_mode: mit` 与 `calibration_dir: dm_calibration`，加载单一辨识文件 [reBot-DevArm_identified.urdf](../config/dm_calibration/reBot-DevArm_identified.urdf)（内嵌辨识质心/惯量、`<dynamics friction>` 库仑摩擦与 `<torque_ripple>` 齿槽参数）；[13_ripple_calibrate.py](../examples/13_ripple_calibrate.py) 传入 `--config rebotarm_dm.yaml` 时可在无碰撞姿态 `[0, -45°, -60°, 0, 0, 0]°` 下完成 DM 齿槽标定并直接写回该 URDF。
2. **串口桥 200 Hz 锁相与通信稳健性**：
   - 将 DM `rate` 从 500/250 Hz 调整为 **200 Hz**（5 ms），与 100 Hz 路径反馈（10 ms）严格 `2:1` 锁相并降低 921600 波特率 USB-CDC 串口负载，消除 250 Hz 下的 16.7 Hz（60 ms）攒包节拍抖动；
   - `DMBus.MAX_FEEDBACK_AGE` 设为 `4 * CONTROL_DT`（133.3 ms）兼容偶发 USB 调度尖峰；在 [rs_bus.py](../rebot_policyik_sdk/rs_bus.py) 修复重复序号时 `monotonic() - feedback_age_s` 微秒级时钟回摆导致的 `Invalid arm feedback timestamp` 误报。
3. **平滑速度前馈 + 主机侧超 5.0 补充阻尼 + 轻积分**：
   - 连续运动与精调阶段向 DM 下发 `vel_ff = clip(v_ref, -1.5, 1.5)`，将腕部跟踪误差直接降低 60%–74%；
   - 达妙协议硬件 `kd` 上限为 `5.0 Nm·s/rad`，不足以阻尼大臂 4340P（40:1）的 2–5 Hz 共振；控制器自动将配置中 `kd > 5.0` 的余量作为主机侧零延迟粘性阻尼叠加到力矩前馈，并配合温和限幅死区积分 `DM_KI` 清零静摩擦偏置。
4. **雅可比 Z 轴拆解定位 J3 Stribeck 黏滑并分轴补偿**：
   - 对实机遥测做末端 Z 轴雅可比分解，定位到末端上下抖动的 ~90% 来自 **J3（力臂 469 mm/rad）的负斜率 Stribeck 摩擦**（低速 2–5°/s 实测 `1.59 Nm`，高速降至 `1.42 Nm`）；
   - 引入 DM 6 轴独立 `friction_scale: [0.70, 0.45, 0.85, 0.50, 0.55, 0.55]` 与平滑过零 `tanh(v / 0.04)`，在不过补 J2（实测 `0.56 Nm`）的前提下将 J3 静摩擦提前抵消 75%，并按大臂/手腕惯量差异最终整定为 `kp=[240, 300, 350, 65, 48, 38]`、`kd=[10.5, 11.0, 11.5, 4.5, 2.8, 2.5]`。
5. **停放零点判定与手动拖动**：回零围绕 `home_deg=[0, -1, -1, 0, 0, 0]°` 按 `home_tolerance_deg: 5.0` 判稳；示例 9 手动拖动复用同一辨识重力模型，对齐 Seeed 拖动体验。

#### 实机量化演进汇总（B601-DM，`45°/s` 示例 12 绕定点连续轨迹）

| 版本 | 关键改动 | `CONE×2` Z 轴 / 3D 抖动 | `PITCH×2` Z 轴 / 3D 抖动 | `YAW×2` Z 轴 / 3D 抖动 | `ROLL×2` 3D 抖动 |
| --- | --- | --- | --- | --- | --- |
| `v2` | 初始 MIT + 速度前馈（`kd=5.0`，CAD URDF） | `0.501` / `0.559 mm` | `0.610` / `0.635 mm` | `0.479` / `0.535 mm` | `0.066 mm` |
| `v8` | 辨识 URDF + 200 Hz 锁相 + 主机补充阻尼 + 轻积分 | `0.294` / `0.346 mm` | `0.358` / `0.369 mm` | `0.270` / `0.339 mm` | `0.019 mm` |
| **`v9`（阶段定版）** | + 分轴 Stribeck 摩擦前馈 + J2/J3/J4 刚度提升 | `0.244` / `0.301 mm` | `0.261` / `0.273 mm` | `0.243` / `0.303 mm` | `0.015 mm` |
| **`v3`（当前最优）** | **+ 200 Hz `urdf_rnea` + 低速 Stribeck 峰补偿 + 18 ms 阻尼 LPF + 速度自适应延迟扣除积分 + 高阻尼比增益** | **纯物理 `0.256 mm`** | **纯物理 `0.213 mm`（峰 `0.62 mm`）** | **纯物理 `0.254 mm`** | **`0.026 mm`** |

6. **点到点 C2 S 曲线减速、统一 MIT 精调时序与静摩擦连续过渡**：
   - **彻底统一 RS/DM 上层精调时序**：移除旧 `POS_VEL` 时代遗留的 `DM_POSE_RESPONSE_TIME`、`DM_POSE_SETTLE_TIME` 及 `self._dm_pose` 特判，并修复 [motion.py](../rebot_policyik_sdk/motion.py) 融合后精调一直被乘以 `POSE_BLEND_RESPONSE_FACTOR`（半速）的问题（改为仅 `traversing` 期间放缓，路径结束即恢复全速 `FINE_RESPONSE_TIME = 0.30 s`）；同时在最后 `100 ms` 且轴速 `≤ 1°/s` 时收紧融合阈值至 `1.0×`（`POSE_BLEND_FINAL_WINDOW`）。
   - **长行程 C2 S 曲线**：[motion.py](../rebot_policyik_sdk/motion.py) 对长行程点到点 `JointSegment`（`> 8.6°`、非回零）在相同速度与加速度上限（`1.4 rad/s²`）下改用 `_scurve` C2 梯形加减速，将 DM-4340P 在 `< 8°/s` 低速黏滑区的停留时间减半（`0.50 s → 0.24 s`）。
   - **低速静摩擦预载、阻尼降噪与 JIT 预热**：[controller.py](../rebot_policyik_sdk/controller.py) 引入速度自适应静态积分（巡航温和，低速收紧死区至 `0.02°`、提升 `DM_KI_STATIC` 与 `DM_I_LIMIT` 且到位后保持不泄放）、点到点低速被动误差导向静摩擦预载（`5.3 Hz` 低通 + `0.023°` 死区，严格 `< Fc`）与 `fine_streaming` 连续 Stribeck（退出时 `40 ms` 平滑淡出），将 `FRICTION_ACCEL_LEAD` 限定于连续扫频，将 `DM_DAMPING_VEL_LPF_TAU` 调至 `18 ms`（压低 21–25 Hz 速度量化力矩毛刺 > 65%）；[policy.py](../rebot_policyik_sdk/policy.py) 初始化时对 `pose_actor` 做空推理预热消除首次融合 `14 ms` 卡顿。
   - **实机验证（DM `0.3 0.3 0.3`）**：耗时 `5.85 s → 4.30 s`，PPO 精调次数 `34 → 17`，交接单拍力矩跳变 `1.002 Nm → 0.193 Nm`（`-81%`），到位误差 `0.63 mm / 0.04°`；仿真 `150 g` 负载即可直接 `PPO 0` 一次到位。
7. **笛卡尔直线（`lin`）与实时发送循环平顺性修复（RS / DM 通用）**：
   - **有界时间结余步进消除调度追尾顿挫**：[controller.py](../rebot_policyik_sdk/controller.py) `_send_tick` 在保持单拍步长严格 `≤ send_period`（满足 `speed / rate` 步长约束）的前提下，引入最多 `2 × send_period` 的调度时间结余并保留固定相位节拍，消除主机 6–10 ms 调度抖动丢弃轨迹时间导致的六轴同步追尾刹车冲击。
   - **无台阶直线起轨与高精度节点 IK**：[motion_planner.py](../rebot_policyik_sdk/motion_planner.py) 将 `linear_pose_trajectory` 逐点 IK 容差收紧至 `1e-7`（兜底 `1.2e-4`）；[motion.py](../rebot_policyik_sdk/motion.py) 与 [controller.py](../rebot_policyik_sdk/controller.py) 改为碰撞校验通过后直接从保持参考位 `reference` 规划 `uniform` 匀速直线（兜底采用前段三次平滑渐隐），消除首点硬替换导致的 `2.9–4.1 mm` 样条起步振铃（参考直线偏差压至 `0.005 mm`，起步加加速度降 **72%–79%**，中段末端保持 `1.00×` 严格匀速）。
   - **DM 起步摩擦与 RS 连续换向优化**：[controller.py](../rebot_policyik_sdk/controller.py) 将 `DM_STICTION_ERR_GAIN` 限定在末端精调阶段（`not motion.traversing`），消除 DM 起步低速反向摩擦跳变（`2.03 Nm`）；RS 在 `ContinuousTrajectoryMotion` 下同步启用 `FRICTION_ACCEL_LEAD` 换向摩擦超前补偿；[hardware_config.py](../rebot_policyik_sdk/hardware_config.py) 与 [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) 支持分轴 `ripple_scale` 6 轴数组。
   - **连续演示锚点与 RS 新辨识 URDF**：[11_tcp_6axis_sweep.py](../examples/11_tcp_6axis_sweep.py)（默认中心调整为 `[0.3, 0.0, 0.4] m`、`RPY [0, 0, 0]°`）与 [12_tcp_point_orbit.py](../examples/12_tcp_point_orbit.py) 均改为以 `FK(q_center)` 锚定连续样条，消除静态重力偏置引起的首尾台阶；RS 替换为最新上游辨识导出的 [ReBot_Arm_RS_identified.urdf](../config/rs_calibration/ReBot_Arm_RS_identified.urdf) 并完成示例 13/14 现场标定。
8. **RS 多谐波齿槽锁相标定、腕部上位机阻尼与末端 IMU 闭环验证**：
   - **分谐波缩放、相位提前与 16 Hz 滚降**：[hardware_config.py](../rebot_policyik_sdk/hardware_config.py) 与 [rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) 新增每轴分谐波 `ripple_scale` 嵌套数组与 `ripple_lead_s`（上限 `5 ms` 推荐值）以及 `16 Hz` 4 阶高频齿槽滚降（`RIPPLE_HF_CUTOFF_HZ = 16.0`），防止高速段 ZOH/CAN 相位滞后反相；[mit_autotune.py](../rebot_policyik_sdk/mit_autotune.py) 与 [14_mit_autotune.py](../examples/14_mit_autotune.py) 阶段 2A 升级为**模型无关两点锁相法（`r=0` vs `r=1`）**，先精准拟合各轴分谐波 `ripple_scale` 与双向 `ripple_lead_s` 再测干净摩擦，同时修复 `--skip-gains` 覆盖原增益的缺陷。
   - **RobStride `rs-00` 硬件 `kd ≤ 5.0` 上位机扩展阻尼与 J3/J4 低速静摩擦补偿**：[rs_bus.py](../rebot_policyik_sdk/rs_bus.py) 严格对 `rs-00` 协议层 `kd` 限幅 `5.0 Nm·s/rad`，[controller.py](../rebot_policyik_sdk/controller.py) 将超出 `5.0` 的部分以 `18 ms` 低通速度滤波在 `250 Hz` 上位机补足（支持腕部更高 `kp` 同时抑制速度量化抖动），并加入 `RS_STRIBECK_BOOST = [0, 0, 0.15, 0.35, 0, 0]` 抑制远臂展低速黏滑。
   - **末端 200 Hz IMU 消融验证**：以独立 H30MINI IMU 固定于 RS 夹爪末端执行 12 组受控 A/B 对照（`X×2` 远臂展与 `PITCH×2`），实测证实：齿槽前馈压低 `1.5–5.5 Hz` 晃动 **62%**、摩擦前馈压低 **30%**、`RS_STRIBECK_BOOST` 压低加速度 **20%** / 角速度 **33%**、`rs-00` 上位机阻尼压低角速度 **33%**、`ki_scale = 0.2` 与 `kd_J2/J3 = 22` 处于全局最优点；并将 J4 调优为 `kp=130, kd=5.8`（消除 `9.3 Hz` 谐振峰，`PITCH×2` `5.5–15 Hz` 降 **16.3%**，见 [rebotarm_rs.yaml](../config/rebotarm_rs.yaml)）。
   - **双机型笛卡尔直线（`lin Y`）零滞后抑振与可选 IMU 诊断工具**：[controller.py](../rebot_policyik_sdk/controller.py) 新增 `_midpath_friction_accel`，为 `PlannedMotion` 多节点 C2 样条（`lin` 直线与 RRT 平滑路径）的中途过零换向同步启用 `FRICTION_ACCEL_LEAD`（末段停车斜坡仍关闭）；[rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) 将 `RIPPLE_HF_CUTOFF_HZ` 提升至 `26.0 Hz` 保留 `40°/s` 下的 `12.6 Hz` J1 齿槽抵消；[mit_autotune.py](../rebot_policyik_sdk/mit_autotune.py) 与 [14_mit_autotune.py](../examples/14_mit_autotune.py) 加入腕部跟踪滞后防过软护栏与 J5 `12+28°/s` 双速寻优；新增 [imu_vibration_diag.py](../tools/imu_vibration_diag.py)（支持 Yesense H30MINI 与 HiPNUC N300PRO 只读自动识别与前后对比出图）。双机型 `(0.3, +0.3, 0.3) ↔ lin (0.3, -0.3, 0.3)` 真机 IMU 验证：RS 更新 J1/J2/J3 `ripple_scale` 与 J5 `kp=120, kd=5.3` 后，`LIN_FWD/BACK` `5.5–15 Hz` 陀螺仪降 **15.9% / 17.2%**、`Z_ptp` 降 **15% / 19%**，且 `X×2 / PITCH×2` 同步降 **11.9% / 22.7%**；DM 保持原腕部 `4310` 增益（`J4=60/4.2, J5=42/2.2`，避免 `4310` 高刚度颤振）并启用 `_midpath_friction_accel` 后，`LIN_FWD/BACK` `1.5–5.5 Hz` 加速度分别降 **11.5% / 12.3%**、`LIN_BACK` `5.5–15 Hz` 陀螺仪降 **14.6%**（另实测确认 RS 重新校准零点后必须重跑示例 13 对齐 `k=126/240` 相位）。
9. **离线 IMU 姿态模态标定、全路径 EI 输入整形与 RS/DM 横向体检闭环**：
   - **按臂展查表的 3 脉冲 EI 输入整形与碰撞安全回退**：[hardware_config.py](../rebot_policyik_sdk/hardware_config.py) 新增 `ModalShaperConfig`（自动发现并加载 `calibration_dir/modal_shaper.yaml`，运行时零 IMU 依赖）及可选机型默认速度 `default_max_joint_speed_deg_s`；[motion.py](../rebot_policyik_sdk/motion.py) 新增宽带 3 脉冲 **EI（Extra-Insensitive）** 输入整形器 `make_ei_shaper`（与 ZVD 同总延迟 $T_d$ 但耐频偏带宽宽 ~40%）、长轨迹最小平滑加减速时间 `min_ramp_s` 及主动让出 GIL 的碰撞校验 `verify_shaped_segment`；[controller.py](../rebot_policyik_sdk/controller.py) 将 `move_linear_pose` 默认改为 `chord` 弦长参数化，并将按姿态查表的 EI 整形统一接入 `move_linear_pose`、`follow_joint_trajectory`（示例 11/12）与多节点 `move_to_pose`（贴障时自动回退未整形样条）。
   - **1 分钟离线模态标定与双机型全场景 IMU 验收**：[imu_vibration_diag.py](../tools/imu_vibration_diag.py) 新增 `--calibrate-modal`（4 组臂展 `±12 mm` 脉冲自由衰减拟合 $f_n(r), \zeta(r)$ 并写入 `modal_shaper.yaml`）、`--run-full-audit`（一次采全 `Ex10 lin Y + Ex11 六轴 + Ex12 CONE` 并输出 6 轴重力/摩擦健康度）与 `--run-posvel-vs-mit`：
     - **B601-RS**（[rs_calibration/modal_shaper.yaml](../config/rs_calibration/modal_shaper.yaml)：`fn=6.64–7.42 Hz`、SNR `12.5–31.4x`，叠加 4 轴摩擦补齐 `friction_scale=[0.70, 0.60, 0.95, 0.90, 0.80, 0.60]`）：全场景复测 `STATIC` 加速度降 **41% / 32%**、`LIN_FWD` `1.5–5.5 Hz` 陀螺仪降 **17.8%**（`1.01 → 0.83°/s`）、`LIN_BACK` `5.5–15 Hz` 降 **14.6%**、`EX11_PITCH` 降 **28.8%**、`EX11_ROLL` 降 **50.0%**，6 轴摩擦残差全部收敛至 `0.010–0.066 Nm`。
     - **B601-DM**（[dm_calibration/modal_shaper.yaml](../config/dm_calibration/modal_shaper.yaml)：`fn=4.69–6.64 Hz, ζ=0.060`，叠加 Stage 2A 锁相 `ripple_scale` / `ripple_lead_s`）：同轨迹 `MIT` vs Seeed LeRobot 遥操同款 `POS_VEL (vlim=32)` 实测表明，当前 `MIT` 全前馈方案 `1.5–5.5 Hz` 角速度低 **>2 倍**（`1.28 vs 2.64°/s`）、垂直直线度 `Z_ptp` 准 **8.4 倍**（`5.14 vs 43.32 mm`），已逼近 4340P 行星减速机背隙与轻阻尼结构刚度的物理下限。

### 4. 基于辨识参数的两阶段 MIT 自动调参（示例 14）
为方便用户在替换自己机械臂的参数辨识文件后自动找到最优 MIT 参数（RS 与 DM 均直接落入最优平滑区间），新增 [mit_autotune.py](../rebot_policyik_sdk/mit_autotune.py) 与 [14_mit_autotune.py](../examples/14_mit_autotune.py)：
- **阶段 1（离线物理初值，`--offline-only`）**：用 Pinocchio `crba` 在工作空间采样计算各轴等效惯量 `I_eff = M_ii(q) + I_armature`、末端雅可比力臂 `L_i` 与辨识静摩擦 `Fc`，按带宽、抗静摩擦扰动下界、40:1 减速器 Stribeck 阻尼裕度及物理阻尼比安全包络 `[min_zeta, max_zeta]`（防止重负载大臂欠阻尼共振及小惯量 4310 腕部过阻尼颤振）自动推导初始 `kp / kd`、推荐频率（RS `250 Hz` / DM `200 Hz`）与保守摩擦前馈比例。
- **阶段 2A（真机分轴摩擦校验）**：在无碰撞安全姿态下以 `6°/s`、`20°/s` 做双向密集正弦扫动，实测 `tau - g(q)`，自动识别 Stribeck 负斜率摩擦并给出安全 `friction_scale`（常规轴低于高速动摩擦 80%，检测到强 Stribeck 时提高至贴近低速黏滑区的 `0.90` 并输出推荐 Stribeck 增益），同时告警重力/走线偏置异常。
- **阶段 2B（真机双速闭环安全寻优）**：通过 `PolicyIK.set_mit_gains()` / `set_friction_scale()` 在不失能不断连的前提下逐轴寻优，对 J1–J3 主轴默认叠加**低速（DM `6°/s`、RS `8°/s`，直击 Stribeck 黏滑与低速齿槽）+ 中速（DM `22°/s`、RS `15°/s`）双速复合打分**（`--single-speed` 可切回单速）；在 `[min_zeta, max_zeta]` 阻尼比包络内对 `kp` 与 `kd` 做对称双向搜索，基于 **16 位编码器位置残差 `q_meas - q_ref`** 做 `1.5–6 / 6–15 / 15–40 Hz` 加窗 FFT 打分，同时对 DM-4310 小惯量电机启用 `10–35 Hz` 速度颤振护栏（RS 仍免疫测速噪声），并内置 **≥5% 不劣化门控**，最终保留注释备份 `.bak` 写回对应配置 YAML。
- **实机验证结果**：自动调参已在 RS 与 DM 双机型真机闭环通过，并对 DM `4340P` 搜索包络收紧为 `kp_max=260, kd_max=15.0, min_zeta=0.68` 防止大臂单轴过调——当次测试中 RS 为 `kp=[150, 215, 215, 125, 130, 105]`、`kd=[14, 20, 22, 5.5, 6.5, 4.6]`、`friction_scale=[0.65, 0.30, 0.65, 0.70, 0.55, 0.40]`；DM 为 `kp=[195, 230, 240, 68, 50, 52]`、`kd=[13, 14, 14.5, 4.5, 2.0, 2.2]`、`friction_scale=[0.90, 0.65, 0.85, 0.50, 0.70, 0.75]`（见 [rebotarm_rs.yaml](../config/rebotarm_rs.yaml) 与 [rebotarm_dm.yaml](../config/rebotarm_dm.yaml)）。

### 5. IK 规划、闭环鲁棒性与笛卡尔直线优化
在完成双机型单 URDF MIT 控制与伺服 GC 冻结后，围绕 IK 规划质量、闭环鲁棒性与实用接口完成了两轮（P0 / P1）系统优化：
1. **精调停滞自动重接近（P0-1）**：[motion.py](../rebot_policyik_sdk/motion.py) 与 [controller.py](../rebot_policyik_sdk/controller.py) 区分可恢复停滞（`RefinementStalled(recoverable=True)`，如大负载下短暂离开 6 mm 局部区或进展停滞）与不安全输出（`recoverable=False`，如策略步长超限或非有限值）。可恢复停滞时控制器自动向已验证的同一目标关节重新靠近 1 次（计入 `diagnostics["reapproaches"]`），不安全策略输出则立即中止保持。
2. **DM 负载工况末段提前融合（P0-2）**：在最后 `250 ms` 近静止减速尾段（轴速 `≤ 2°/s`），将融合触发阈值由 `1.5×` 下调至 `1.15×`（`POSE_BLEND_TAIL_ENTRY_RATIO`），使 DM 携带 `150 g` 负载时的静态垂坠无需停下重启即可连续融合（仿真 `reference_restarts: 1 → 0`，单拍速度跳变减半），空载/轻载零误触发。
3. **齿槽前馈在线错相自保护（P0-3）**：[rs_tracking.py](../rebot_policyik_sdk/rs_tracking.py) 新增 `RipplePhaseGuard` 并接入 RS/DM 反馈环。在近似匀速段（`|v| ∈ [4, 35]°/s`、`|a_ref| ≤ 0.35 rad/s²`）且建模脉动足够大（`rms ≥ 0.08 Nm`、行程 `≥ 20°`）时，联合检验高通力矩与齿槽模型的回归斜率 `α < -0.25` 与皮尔逊相关 `r < -0.45` 持续 `0.40 s`，仅对确认错相的单轴在 `0.15 s` 内平滑衰减关闭并提示重跑示例 13。
4. **直线快速路径 + 升级数值 IK（P1-1）**：[motion_planner.py](../rebot_policyik_sdk/motion_planner.py) 在 `path_to()` 入口增加直线无碰撞快速通道（首选分支直连无碰时直接跳过 OMPL，`path_to` 耗时降至 `~1.4 ms`）；`solve_ik()` 引入 active-set 限位投影、奇异值自适应 LM 阻尼与回溯线搜索（单次求解 `~0.4 ms`）；`goal_postures()` 在多分支排序中加入最小奇异值 $\sigma_{\min}$ 惩罚，避开病态奇异分支同时保留近距局部早停。
5. **多段 RRT 绕障 C2 样条平滑（P1-2）**：[motion.py](../rebot_policyik_sdk/motion.py) 新增 `HardwareGeometry.smooth_path()` 与 `JointTrajectorySegment.tail_limits()`。对 `>= 3` 路点的 RRT 绕障路径（含回零绕障）在规划线程上按 `0.30 → 0.16 → 0.08` 生成角点圆弧锚点、使用弦长参数化（`parameterization="chord"`）并逐段做 `edge_valid` 碰撞复核，通过则连续流式滑过中间拐点不降速停车，狭窄通道碰撞时自动回退至分段折线；正弦往返（示例 11/12）与笛卡尔直线继续默认使用均匀参数化（`parameterization="uniform"`），避免往返拐点曲率尖峰。
6. **碰撞校验的笛卡尔直线接口（P1-3）**：新增 `PolicyIK.move_linear_pose()`、`RebotArmEndPose.move_linear_pose()` 与交互终端 `lin x y z [roll pitch yaw]`，并配套 [15_cartesian_square_lin.py](../examples/15_cartesian_square_lin.py)（正面竖直 YZ 与基座面水平 XY 垂直朝下画正方形，支持 `--planes`、`--cycles 0` 持续循环与 `--no-refine`）。按 `5 mm / 2°` 沿 SE(3) 测地线连续求解 6D IK，在动电机前完整校验限位、分支连续性、逐段碰撞与 C2 样条内部碰撞（并在规划期发生轻微编码器漂移时保留完整已校验直线样条，走短 `start_bridge` 后严格按直线执行），默认 `refine=True` 自动衔接末端 6D PolicyIK 融合与 `< 1 mm / 1°` 闭环确认。

## 开始训练

在本目录执行。环境使用 Python 3.12、MuJoCo 3.8.1、Stable-Baselines3 2.9.2 和 CPU 版 PyTorch 2.9.1。依赖已锁定为 Linux x86-64 版本。

```bash
uv sync --frozen --python 3.12
uv run --frozen python -m rebot_policyik.train --steps 1000000 --out runs/rs
```

RS 默认起点为 J1 至 J6 的 `[0, 80, 75, 0, 0, 0]` 度，初始 TCP 约为 `[0.5011, 0, 0.4048]` 米。每次重置时，在该名义姿态附近分别对六轴采样（半宽为 32、18、20、12、20、10 度），用正运动学得到目标 XYZ，并筛除接触构型和 TCP 低于 5 cm 的样本。策略只接收目标位置和状态反馈。更改起点会改变机械臂的初始构型，随机目标的采样区域仍以名义姿态为中心。

若只训练一对起点和目标，可直接给出两者。以下目标距起点约 96.5 mm。

```bash
uv run --frozen python -m rebot_policyik.train \
  --start-deg 0 80 75 0 0 0 --goal 0.472 -0.055 0.331 \
  --steps 65536 --out runs/my-point
```

`--goal X Y Z` 使用米，手动指定时请给出机械臂可达的坐标。`--tolerance` 使用米，默认 0.01，可按任务要求调整。每次训练使用新的输出目录。PPO 按完整 rollout 更新，所以实际步数会向上取整到 `256 × --envs` 的倍数（默认四个环境）。最终权重保存在 `policy.zip`，训练期间约每 5 万步保存一次权重到 `checkpoints/`，各回合指标写入 `monitor/*.monitor.csv`。

本机已训练好多目标示例权重，可在相同任务上继续训练。`--steps` 表示本次追加的步数，`--resume` 也可指向中途保存的检查点。

```bash
uv run --frozen python -m rebot_policyik.train \
  --resume runs/multigoal-demo/policy.zip --steps 300000 --out runs/rs-continued
```

## 多核并行采样

`--parallel --envs 4` 启动四个独立的 MuJoCo 采样进程。各环境使用不同的随机种子，主进程把四个环境的经验合成一批，更新同一个 PPO 策略。`--steps` 是所有环境的合计采样步数。省略 `--parallel` 时，各环境在主进程中依次执行。

```bash
uv run --frozen python -m rebot_policyik.train \
  --resume runs/multigoal-demo/policy.zip --parallel --envs 4 \
  --tensorboard --steps 100000 --out runs/rs-parallel
```

要边训练边看机械臂，把上面的 `--tensorboard` 换成 `--render`。四个采样进程会把各自当前的关节位置、目标和误差传给主进程，在一个窗口内同步绘制。实时播放会限制采样速度。

## 边训练边看

在图形桌面的终端执行下面的命令。MuJoCo 将四台机械臂排成 2×2，从左上至右下依次为 Arm 1 至 Arm 4。每格的绿色圆点是该环境的目标，左上角显示当前夹爪中心到目标的距离（mm），窗口标题显示 PPO 累计采样步数。左键拖动可同步旋转视角，滚轮可缩放，空格可暂停或继续。关闭窗口或按 Esc 会结束本次训练，并把最近完成更新的策略保存为输出目录中的 `policy.zip`。

```bash
uv run --frozen python -m rebot_policyik.train \
  --resume runs/multigoal-demo/policy.zip --parallel --envs 4 \
  --steps 16384 --render --out runs/rs-visual
```

下图依次展示 RS 和 DM 从各自权重续训时的四个并行环境。每格显示该环境的末端位置误差。

![RS 和 DM 的四环境并行 PPO 采样](assets/train-xyz.gif)

要观察从零开始的学习过程，可以去掉 `--resume` 和后面的权重路径。只查看曲线时，把 `--render` 换成 `--tensorboard`，训练就能以无窗口模式运行。

两种模式都会将指标写入本次输出目录的 `tensorboard/`。在项目根目录的另一终端启动一次 TensorBoard，即可在浏览器里切换不同训练记录。

```bash
uv run --frozen tensorboard --logdir runs --host 127.0.0.1 --port 6006 --reload_interval 2
```

打开 [本机 TensorBoard](http://127.0.0.1:6006/)，在 Scalars 中查看 `rollout/ep_rew_mean`（平均回报）、`rollout/success_rate`（最近最多 100 个已结束回合的成功比例）和 `reach/final_mean_error_mm`（本次 rollout 内已结束回合的末段平均误差，单位 mm）。采样曲线包含所有训练环境，每收集完一批样本更新一次，默认每批 1,024 步。

## 评估

评估会加载权重和训练时的任务设置，使用确定性动作。对多目标策略，以下命令在另一组随机种子上统计成功率。

```bash
uv run --frozen python -m rebot_policyik.evaluate runs/multigoal-demo/policy.zip --episodes 100 --seed 10000
```

下图用随附的 XYZ 权重各评估一个回合（随机种子 `10005`）。两款机械臂分别采样目标。下方曲线按对数刻度显示位置误差（mm），白线为 RS，红线为 DM，低于 0.001 mm 的值画在底线上。

![RS 和 DM 在四秒 XYZ 评估回合中的轨迹和位置误差](assets/eval-xyz.gif)

复现固定目标示例（已生成的示例权重位于 `runs/fixed-demo/policy.zip`）。

```bash
uv run --frozen python -m rebot_policyik.evaluate runs/fixed-demo/policy.zip --episodes 1
```

可以用 `--start-deg`、`--goal` 覆盖评估任务。用 `--random-goals` 强制随机采样，例如用它检查固定目标策略的泛化。在有图形桌面的机器上，加 `--render` 可以观看机械臂向绿色目标点运动。多目标训练所得策略也可以单独测试一个点。

```bash
uv run --frozen python -m rebot_policyik.evaluate runs/rs/policy.zip \
  --start-deg 0 80 75 0 0 0 --goal 0.472 -0.055 0.331 --episodes 1 --render
```

每回合最多 4 秒。成功要求完整运行到时限，且最后 1 秒（30 个控制步）的平均 TCP 欧氏距离不超过设定容差。在控制步末检测到模型接触时，该回合提前结束并计为失败。详细输出（`--details`）中的 `end_error_mm` 是最后一步误差，`tail_mean_mm` 是最后窗口的平均误差（提前结束时取已有样本），`success` 是按上述规则计算的结果。评估时的 `--tolerance` 只改变判定阈值。

### 精稳模式

给旧策略续训时加 `--precision`，训练容差切换为 1 mm。机械臂在距离目标 75 mm 以内逐渐缩小关节参考增量，并用实测关节速度做阻尼。奖励鼓励持续贴近目标，并对从 10 mm 内重新退出的动作扣分。运行时仍由 PPO 给出六轴动作。模式和容差一起保存在新权重中，后续恢复训练和评估会自动读取。

```bash
.venv/bin/python -m rebot_policyik.train \
  --resume runs/rs-grid-20261203-100526/policy.zip --precision \
  --envs 4 --steps 32768 --seed 8421 --out runs/my-precision
.venv/bin/python -m rebot_policyik.evaluate runs/my-precision/policy.zip \
  --episodes 100 --seed 20000
```

精稳模式把整整最后 1 秒的最大误差用于成功判定。`held_all_tail_steps` 是最后 30 个采样点全部在容差内且无碰撞的回合数。`reexited_10mm` 统计首次进入 10 mm 后又退出的回合，分母为曾进入的回合数。`median_settle_s` 统计最终守住 10 mm 的回合，从起点到最后一次进入该范围并保持到结束的时间中位数。要在两种模式下按同一标准比较，评估都加 `--tolerance 0.001`，看 `held_all_tail_steps`。

### 0.1 mm 伺服反馈策略

`--servo-feedback` 在 PPO 的动作输出层加入局部运动和伺服响应的拟合模型。标定在离线仿真中完成，分别采样关节小位移对应的 TCP 变化，以及一个控制周期后的关节速度。拟合参数随权重一起保存。130 mm 以外沿用 PPO 接近动作，130 到 60 mm 之间平滑过渡。在 60 mm 以内，PPO 调节各轴接近速度，反馈层根据当前 TCP 误差及相邻两次关节速度输出六轴参考增量。推理输入为 44 个观测量，运行时无需加载 Pinocchio 或求解雅可比。

从已训练的 1 mm 策略复现本机的微调，或直接播放保存的结果：

```bash
.venv/bin/python -m rebot_policyik.train \
  --resume runs/rs-precision-32k/policy.zip --servo-feedback \
  --steps 16384 --envs 4 --seed 17431 --out runs/my-servo-feedback
.venv/bin/python -m rebot_policyik.evaluate models/rs/b601_rs_ppo.zip \
  --seed 91000 --episodes 5 --render
```

从保存的伺服反馈权重继续训练时只需 `--resume`，已有标定会自动加载。加 `--parallel --envs 4 --render` 可在同一窗口观看四个环境训练。默认验收要求在最后 30 个采样点都守住 0.1 mm。历史自写 DLS 对照脚本位于 [benchmark.py](../runs/rs-servo-16k/benchmark.py)，文件开头给出了在本机复跑 Pinocchio 对照的命令。

累计 248,656 步的权重在独立种子 91000–91199 上通过验收。两种方法均在 200 个目标上全程守住最后 1 秒的 0.1 mm 容差，无碰撞。进入 0.1 mm 并保持到结束的中位时间为 PolicyIK 0.77 秒、项目自写的固定参数 DLS 1.48 秒，首次进入后再退出的回合数分别为 0 和 15。这组结果来自固定起点、静止目标、无传感器噪声的仿真。[独立验收记录](../runs/rs-servo-16k/holdout-paired.json) · [原目标复测](../runs/rs-servo-16k/previous-paired.json)

### 同窗口对比 Seeed 官方纯位置 IK 与 PolicyIK

在桌面终端运行下列命令。左侧使用所选型号配置中的 URDF 和本项目复现的 Seeed 纯位置求解算法，右侧默认使用 RRT-Connect 和 PolicyIK 精调。输入一行基座系绝对 XYZ（米），两侧从各自当前姿态走向同一个目标。首个目标从相同的六轴姿态开始，连续换点保留关节角、速度和伺服参考。输入 `q` 关闭对比窗口，遇到接触可在窗口按 R 重置两侧。[Seeed 官方纯位置示例](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/example/sim/ik_sim.py#L40-L47)

```bash
./compare-ik.sh --interactive
```

动图先展示 RS，再展示 DM。下方曲线按对数刻度显示末端位置误差（mm），白线对应左侧的 Pinocchio，红线对应右侧的 RRT-Connect + PolicyIK。

![RS 和 DM 的两种 IK 轨迹与末端误差对比](assets/compare-ik.gif)

Seeed 每个目标从当前实测仿真关节角求解一次，再用求出的关节角驱动伺服。两侧使用同一 MuJoCo 模型、关节增量上限、PD 增益、力矩上限和重力前馈，每个物理子步检查接触。两边关节范围取策略范围、所选 URDF 与 MuJoCo 限位的交集，PolicyIK 的观测沿用训练时的归一化。终端的 `ik_failed` 表示对比求解器未收敛，`timeout` 表示仿真运动超时，`contact` 会列出发生接触的部件。报告把求解残差与 MuJoCo 中实际夹爪误差分开记录。

以下命令复现连续目标测试，混合控制每个目标最多 30 秒，两侧要求误差连续 7 个控制采样点在 1 mm 以内。加 `--controller policy` 可复测原纯策略及其 15 秒连续目标时限。报告包含规划段数、直连检查结果、首次交接误差及实际采用的 PolicyIK 精调步数。去掉 `--headless` 可实时观看。

```bash
./compare-ik.sh --headless --goal 0.46 0.03 0.36 --goal -0.1679559 -0.012525 0.3996063
```

默认的独立随机目标对照沿用原纯策略和固定起点，每回合 4 秒，最后 1 秒的所有样本都在 0.1 mm 以内且无接触才算成功。默认运行 `./compare-ik.sh` 连续显示随机目标；加 `--headless --seed 91000 --episodes 200` 可复测固定的 200 个目标，`--output 新文件.json` 保存逐点报告。[混合控制连续目标记录](../runs/rrt-connect/continuous.json) · [原纯策略连续目标记录](../runs/rs-servo-16k/seeed-aligned-sequence.json) · [200 个独立目标记录](../runs/rs-servo-16k/seeed-aligned-holdout.json)

对比模型和算法对应 Seeed 提交 `131dcf2`，从本项目本地加载。它使用项目的 Python 环境和本机 lerobot 环境中的 Pinocchio。换机器可用 `PINOCCHIO_SITE` 指定包含 `pinocchio/` 的 site-packages。

### 首次真机影子验证

在本机以 30 Hz 读取六轴编码器（RS 使用 mechPos 寄存器 0x7019）并计算 TCP 位置，随后在内存电机上调用已安装 SDK 的 `start()` 与 `move_to_ik()`。程序仅请求位置反馈，可在电机未使能时运行。

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow --output runs/my-first-shadow.json
```

下图使用已有的 RS 编码器记录离线回放预检。红线表示模拟末端沿基座 Z 轴的位移，目标为上移 5 mm。

![RS 模拟上移 5 mm 的位移曲线与末端误差](assets/shadow-lift.gif)

报告的 `live_shadow` 保存 120 组原始实测位置和正运动学坐标。程序逐帧使用实机 SDK 的反馈检查，`tolerated_zero_readings` 记录零位容差覆盖的帧数和最低读数。若有反馈超限，`outside_joint_details` 给出关节号、超限帧数和角度范围，程序跳过运动回放并以状态码 2 退出。仿真将末帧容差内的微小负读数建模为固定编码器偏差，模型从合法角度启动，并将同一偏差用于模拟反馈与关节位置目标的坐标换算。

本机两轴零位标记对齐后的只读采样中，J2 最低为 −0.07813°，J3 最低为 −0.11230°。在相同零位条件下，下面的命令先采样并回放，再试走。报告的 `j2_zero_tolerance_deg` 和 `j3_zero_tolerance_deg` 显示实际采用的反馈容差。

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow \
  --output "runs/up5-hybrid-$(date +%Y%m%d-%H%M%S).json" && \
.venv-hardware/bin/python examples/policyik_xyz.py --up-5mm
```

起点合格后，从最后一组实测角度在 MuJoCo 中回放基座 +Z 5 mm。内存电机按 MIT 模式接收指令，RS 与 DM 均回放 MIT 增益和辨识重力前馈。关节参考变化上限为每轴 0.05 rad/s。`simulated_from_last_measurement` 保存每个伺服周期的结果。采样超时、仿真中接触、下沉超过 1 mm、上移超过 6 mm、侧偏超过 2 mm 或末秒误差超过 1 mm 均会使预检失败。真机接管和实际运动仍需现场验证。读取及 SDK 回放默认使用项目的 `.venv-hardware/bin/python`，可通过 `--reader-python` 指定解释器，通过 `--config` 指定真机 YAML。

已保存的编码器数据可用 `hardware_shadow --from-capture` 离线复测。例如，使用上面生成的采样文件：

```bash
.venv/bin/python -m rebot_policyik.hardware_shadow --from-capture runs/my-first-shadow.json --output runs/rs-hybrid-replay.json
```

### RS 单策略 MIT 回调的离线验证

在项目目录运行以下命令。程序从 PPO 权重导出确定性策略，用本机硬件 Python 加载项目内的 RS 配置，回放上次采集的编码器记录，再从仿真训练起点做基座 +Z 5 mm 的闭环试验。SDK 的六个电机句柄均由内存记录器提供，整个命令可在 CAN 断开的情况下运行。

```bash
.venv/bin/python -m rebot_policyik.verify_rs_mit --capture runs/my-first-shadow.json
```

复查某份已有报告时，加 `--capture 报告路径 --from-capture` 即可按该记录的实测起点检查。此命令只读取文件。

离线回调根据 XYZ 和六轴反馈以 30 Hz 更新关节参考，使用项目内的 `gripper_end` 模型、按实测角度计算的重力前馈和内存电机组。回放按 RS 配置的 MIT 发送频率输出位置参考、零期望速度、各轴增益与重力力矩。[RS 回调实现](../rebot_policyik/rs_mit_trial.py)

需要保留硬件 Python 可加载的策略时，可加 `--save-actor runs/rs-servo-16k/actor.pt`，输出路径须为新文件。诊断回调是 `RSMITTrial(actor_path, latest, holding_reference, hold)`。由已经负责机械臂保持的控制器在自己的 SDK 循环内调用它，提供带单调时钟时间戳的六轴实测角度和速度、当前保持参考，以及接管保持的回调。当前实现只控制六轴，首次试验固定为 4 秒。参考变化限制为每轴 0.05 rad/s，试验结束、反馈超时、关节越界或轨迹越出本次试验范围时，控制权交回保持回调。本节的验证命令使用内存电机。上面的公开 `PolicyIK` 接口管理实际六轴电机的生命周期。

### 本机示例结果

- 多目标策略训练了 98,304 步。从默认起点测试种子 10000–10099 生成的 100 个新目标，在 10 mm 容差下成功 100 次。各回合最后 1 秒平均误差的均值为 0.78 mm。[逐回合记录](../runs/multigoal-demo/eval-100.txt)
- 固定目标策略训练了 65,536 步。对上面的单个固定目标，确定性评估从 96.5 mm 初始误差降至最后 1 秒平均 0.15 mm。相同起点和目标下，始终输出零增量的对照为 67.63 mm。

## PolicyIK 的 RS 适配

环境采用 PolicyIK 的累积关节参考、参考与实测关节差值、末端局部坐标系的双尺度位置误差以及随误差缩小的动作增益。奖励同时考虑距离、刷新最佳误差的进展和在容差内的停留。关节位置伺服器在重力下跟踪参考，力矩和关节参考受 RS 模型限幅。训练从随机权重开始，每个回合只跟踪一个位置目标。[PolicyIK 论文](https://arxiv.org/abs/2611.05372) · [作者的 OpenArm / Isaac Lab 实现](https://github.com/Tinaliu0123/PolicyIK)

现场试用中，从近零位指令 `0.3 0.3 0.3` 后，编码器正运动学报告 `0.299603 0.300020 0.299917` m，对应位置误差约 0.41 mm。此数值来自编码器估算。SDK 0.4.10 的失败后保持行为另以 MuJoCo 模拟电机验证，依次输入可达目标、被拒目标、可达目标，直至操作者输入 `q` 才回零失能。[模型说明](../models/THIRD_PARTY_MODELS.md)
