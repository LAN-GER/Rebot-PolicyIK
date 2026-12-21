# B601 模型来源 / Model provenance

RS 和 DM 的运动学 URDF、外观和碰撞 STL 均取自 Seeed 官方提交 `131dcf2c252802be54903e3f14c3222e16ce4125`。本项目按型号存放网格，URDF 中的网格路径相对于同目录的 `meshes/`。正运动学和 Pinocchio 对比均读取所选配置中的 URDF。[官方模型 / Official assets](https://github.com/Seeed-Projects/reBotArm_control_py/tree/131dcf2c252802be54903e3f14c3222e16ce4125/urdf)

Each profile selects a kinematic URDF for forward kinematics and the Pinocchio baseline. The STL files match the pinned Seeed revision. Mesh paths are relative to the packaged URDF directory. When loading geometry with Pinocchio, pass that directory in `package_dirs`. [RS URDF](rs/b601_rs.urdf) · [DM URDF](dm/b601_dm.urdf)

RS 的实测辨识 URDF 位于 [config/rs_calibration](../config/rs_calibration/)，DM 的实测辨识 URDF 位于 [config/dm_calibration](../config/dm_calibration/)，均由上游动力学参数辨识仓库 [Parameter-Identification](https://github.com/hopcan/Parameter-Identification) 辨识完成后导出（运行时前馈依赖 `rebot-dynamics-id`，见[许可证](LICENSE-rebot-dynamics-id)）。

The calibrated RS and DM URDFs under [config/rs_calibration](../config/rs_calibration/) and [config/dm_calibration](../config/dm_calibration/) are exported from the upstream dynamics identification pipeline [hopcan/Parameter-Identification](https://github.com/hopcan/Parameter-Identification) (runtime feedforward uses `rebot-dynamics-id`; see [license](LICENSE-rebot-dynamics-id)).

## B601-RS

RS 的 URDF 总质量为 6.5503 kg，每侧手指质量为 55.9 g，行程为 0–50 mm。MuJoCo 使用相同的连杆质量、质心、惯量和关节范围。训练场景保留位置伺服和夹爪联动，SDK 将指部碰撞凸包沿两侧完整行程扫掠。更新 RS 场景后，可从仓库根目录运行 `python tools/build_sdk_collision.py` 重建避碰模型。[训练场景](rs/rs_arm.xml) · [避碰模型](rs/rs_collision.xml)

The MuJoCo scene uses the official link dynamics and joint frames. The project-specific position servos, gripper coupling, contact exclusions, floor and goal marker derive from the [RS Web simulation](https://github.com/LAN-GER/reBot-B601-RS-for-mujoco_sim). The auxiliary slide uses joint armature for numerical inertia. The SDK collision model sweeps the finger parts across their full travel. The bundled PPO retains its training observation scales. Commands use the intersection of the policy range and the physical joint limits.

## B601-DM

DM 的 MuJoCo 场景按 URDF 加载彩色外观网格。规划使用连杆碰撞网格的凸分片，两个被动手指各自覆盖完整行程，保留底座与相邻第一连杆的装配排除。运行 `python tools/build_dm_model.py` 可从本项目的 DM 配置、URDF 和网格重建场景。两个构建工具需要 NumPy 和 SciPy，DM 工具还需要 PyYAML。[DM 场景](dm/dm_arm.xml)

DM uses the official link inertias and end_link frame. Visual meshes carry the URDF materials. Collision checks use convex partitions of the link meshes and full-travel envelopes for the passive fingers. The bundled PPO checkpoints and inference actors are project-trained artifacts.

## Six-dimensional PolicyIK

`b601_dm_pose.pt` and `b601_rs_pose.pt` are locally trained TorchScript actors for pose refinement. Their matching `*_pose_ppo.pth` checkpoints contain the policy, value function, optimizer and model metadata. Both used seed 1612, 4096 MuJoCo forward-kinematics pairs and 200 clipped PPO updates of 4096 transitions each. Training simulates tracking delay and friction with a local approximation. The full robot and contacts are checked separately in the SDK. See the [training code](../rebot_policyik/train_pose.py) and [evaluation protocol](../docs/development-notes.en.md#6d-pose-refinement).
