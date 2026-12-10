# B601-DM 辨识文件

此目录存放同一次 DM 辨识导出的一个 URDF 和一个关节动力学 YAML。DM 的位姿控制默认使用位速模式（`POS_VEL`）；[DM 动力学配置](../rebotarm_dm_dynamics.yaml) 通过 `calibration_dir` 加载该目录中的辨识文件（供示例 9 重力补偿与示例 10 `--config rebotarm_dm_dynamics.yaml` 使用）。
