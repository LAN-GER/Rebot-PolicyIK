# B601 模型来源 / Model provenance

RS 和 DM 的运动学 URDF 与引用的网格来自 [Seeed-Projects/reBot-DevArm / Rebot_Arm_description](https://github.com/Seeed-Projects/reBot-DevArm/tree/12bd0fb5fc7aeb0eb3539bb0bf3e4b8de6fb0b4e/Rebot_Arm_description)（[CERN-OHL-W-2.0](LICENSE-reBot-DevArm)）。本地改动包括相对网格路径和以下几何、联动修正。关节限位不变。规划时，每个碰撞体增加 0.75 mm 搜索余量，RS 的 Link2 与 Link5 之间单独判定。

The [RS](rs/b601_rs.urdf) and [DM](dm/b601_dm.urdf) kinematics and referenced meshes derive from the pinned Seeed revision with the local changes below. When loading geometry with Pinocchio, pass the URDF directory in `package_dirs`. The arm-specific identified dynamics and learned weights remain tied to their original experiments.

RS 的实测辨识 URDF 位于 [config/rs_calibration](../config/rs_calibration/)，DM 的实测辨识 URDF 位于 [config/dm_calibration](../config/dm_calibration/)，均由上游动力学参数辨识仓库 [Parameter-Identification](https://github.com/hopcan/Parameter-Identification) 辨识完成后导出。SDK 直接用 Pinocchio 读取这些文件并计算前馈力矩。

The calibrated RS and DM URDFs under [config/rs_calibration](../config/rs_calibration/) and [config/dm_calibration](../config/dm_calibration/) are exported from the upstream dynamics identification pipeline [hopcan/Parameter-Identification](https://github.com/hopcan/Parameter-Identification). The SDK loads these files directly with Pinocchio to compute feedforward torques.

## B601-RS

随包 RS 标定模型的关节坐标、限位、固定末端和 link1 网格偏移已与 [Hopcan 固定夹爪模型](https://github.com/hopcan/Parameter-Identification/blob/b7fda9b10dbfb496b41e1b132d32cc1034b23375/Dynamic-Parameter-Identification/reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_sim.urdf) 对齐。保留了原实验的惯量、摩擦和齿槽系数，未重新采集或拟合。坐标更新会略微改变动力学前馈。真机使用时，请使用同一台机械臂的辨识与标定结果。

The bundled RS calibration uses the joint frames, limits, fixed TCP and link1 mesh offsets from the [Hopcan fixed-gripper model](https://github.com/hopcan/Parameter-Identification/blob/b7fda9b10dbfb496b41e1b132d32cc1034b23375/Dynamic-Parameter-Identification/reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_sim.urdf). It retains the original identified inertias, friction and cogging coefficients without refitting. The frame correction slightly changes feedforward torque. Use matching identification and calibration data from your own arm for hardware operation.

RS 的 Link2、Link5 碰撞体和夹爪参数取自 [Seeed 6c41810](https://github.com/Seeed-Projects/reBot-DevArm/tree/6c4181072bb7d371caf1bd7dc5b5a7aa642cb342/Rebot_Arm_description/RS)。两条连杆之间的最小规划间隙为 0.5 mm。夹爪单指参数为 32 N 和 0.024 m/s。共用位置伺服的输出上限为 ±64 N，实际输出取决于位置误差。调用方需要按速度参数限制位移指令的变化率。

RS uses the Link2 and Link5 collision parts and gripper limits from Seeed 6c41810. Only the Link2–Link5 pair uses 0.5 mm minimum planning clearance. Each finger is rated at 32 N and 0.024 m/s in the model. The shared position servo limits output to ±64 N. Actual force depends on position error. Callers must rate-limit position targets using the speed metadata.

RS 的 URDF 总质量为 6.5503 kg，每侧手指质量为 55.9 g，行程为 0–50 mm。MuJoCo 使用相同的连杆质量、质心、惯量和关节范围。训练场景保留位置伺服和夹爪联动，SDK 将指部碰撞凸包沿两侧完整行程扫掠。更新 RS 场景后，可从仓库根目录运行 `python tools/sync_rs_scene.py` 重建避碰模型。[训练场景](rs/rs_arm.xml) · [避碰模型](rs/rs_collision.xml)

The MuJoCo scene uses the official link dynamics and joint frames. The project-specific position servos, gripper coupling, contact exclusions, floor and goal marker derive from the [RS Web simulation](https://github.com/LAN-GER/reBot-B601-RS-for-mujoco_sim). The auxiliary slide uses joint armature for numerical inertia. The SDK collision model sweeps the finger parts across their full travel. The bundled PPO retains its training observation scales. Commands use the intersection of the policy range and the physical joint limits.

RS 两侧凸字沿局部滑轴各回退 0.10 mm，闭合时留约 0.047 mm 间隙。可用 `python tools/sync_rs_scene.py --step-dir /path/to/Rebot_Arm_description/RS` 重新导入 Link2 的 110 个、Link5 的 25 个和夹爪的 113 个凸包。仿真用 `joint7_servo` 驱动单指位移（米），两侧滑块同号，齿轮被动跟随。电机反馈角与几何角需要单独标定。

The remaining arm links retain their original collision geometry. Both wordmarks are recessed by 0.10 mm. The simulated pinion follows the left slide at 118.110641345 rad/m. Its inertia is numerical. Damping is distributed across the transmission. The SDK planner omits the internal gear and sweeps each moving hull. Hardware control remains six-axis.

## B601-DM

DM 的夹爪限值取自 [Seeed 的 DM URDF](https://github.com/Seeed-Projects/reBot-DevArm/blob/a5dc7d8b2c822d90ede0bb0dd4796822a998216d/Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf)。单指为 32 N、0.024 m/s，从动齿轮为 2.83465539228 rad/s。两个 MuJoCo 场景从 URDF 读取单指限值。动态场景的共用位置伺服合计限幅为 ±64 N，实际输出取决于位置误差。调用方需按速度参数限制位置指令的变化率。

The DM URDF follows Seeed's per-finger limits of 32 N and 0.024 m/s and a passive pinion limit of 2.83465539228 rad/s. Both MuJoCo scenes carry the per-finger metadata from the URDF. The dynamic scene caps the shared position servo at ±64 N. Actual force depends on position error. Callers must rate-limit position commands.

新版 DM 的单指仿真行程从 28.5 mm 增至 50 mm，规划包络覆盖完整行程。J1–J6 限位保持不变。规划器和运行时保护只对经几何校验、标称间隙为 1.5 mm 的 `link4` 与 `link6` 相切分片允许最多 0.2 µm 的数值误差。

The DM simulation and planning envelope cover 50 mm of travel per finger, up from 28.5 mm. J1–J6 retain their original limits. The planner and runtime guard accept up to 0.2 µm of rounding error only for geometrically verified `link4` and `link6` hull pairs tangent at the nominal 1.5 mm clearance.

DM 使用精确直角。左右指碰撞 STL 由对应指身、滑座、限位件和交叉齿条重建。腕部按安装面和凸缘分片。规划使用连杆碰撞网格的凸分片，两个被动手指各自覆盖完整行程，保留底座与相邻第一连杆的装配排除。运行 `python tools/build_dm_model.py` 可从本项目的 DM 配置、URDF 和网格重建场景。两个构建工具需要 NumPy 和 SciPy，DM 工具还需要 PyYAML。[规划模型](dm/dm_arm.xml) · [动态仿真](dm/dm_reach.xml)，通过 `finger_servo` 设置左指位移（米），右指反向跟随。

DM uses exact right angles and splits hulls along the wrist recess. Finger collision meshes use their own crossed racks. The dynamic scene couples the opposite slides, while the SDK sweeps all four parts per finger. Both arms verify legacy weights and identified gravity against the matching original frames on a copy. Live FK uses the configured URDF. The bundled PPO checkpoints and inference actors are project-trained artifacts.

## DM 与 RS 的齿轮联动 / Rack and pinion

两款夹爪均由两根交叉齿条和一个 16 齿齿轮联动，齿距约 3.324841 mm。DM 从掌座网格分离出齿轮、转子和紧固件，保留固定导轨，并按闭合时的齿槽位置校正初始相位。两款齿轮的显示网格在齿侧沿切向最多修整 0.04 mm，齿顶外径、碰撞网格和裕量不变。可用 `python tools/sync_gripper_visuals.py /path/to/Rebot_Arm_description` 从上方固定版本的原始 STL 重新生成这些显示网格。

在动态场景中，只需设置 DM 的 `finger_servo` 或 RS 的 `joint7_servo`，再调用 `mj_step`。`rack_pinion` 约束使 `pinion_joint` 绕掌座局部 −X 轴被动转动，单指 50 mm 对应约 338.36°。直接写入关节位姿时，须在 `mj_forward` 前同步齿轮角度，参考 [ReachEnv.reset_gripper](../rebot_policyik/env.py)。几何转角不用于电机反馈或硬件标定。

Both dynamic scenes use the same 16-tooth transmission at 118.110641345 rad/m of single-finger travel. DM retains its own rail, rotor and gear, phased at closure. Both visual pinions have up to 40 µm of tangential flank relief to clear the rack corners. The pinion uses numerical inertia only and has no actuator or separate contact hull. The six-axis SDK planning scenes retain the original swept collision envelopes.

## Six-dimensional PolicyIK

`b601_dm_pose.pt` and `b601_rs_pose.pt` are locally trained TorchScript actors for pose refinement. Their matching `*_pose_ppo.pth` checkpoints contain the policy, value function, optimizer and model metadata. Both used seed 1612, 4096 MuJoCo forward-kinematics pairs and 200 clipped PPO updates of 4096 transitions each. Training simulates tracking delay and friction with a local approximation. The full robot and contacts are checked separately in the SDK. See the [training code](../rebot_policyik/train_pose.py) and [evaluation protocol](../docs/development-notes.en.md#6d-pose-refinement).
