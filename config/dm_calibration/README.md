# B601-DM 辨识文件

此目录仅需存放一个参数辨识后的 DM URDF 文件（当前为 `reBot-DevArm_identified.urdf`，辨识惯量、质心、`<dynamics friction="..."/>` 摩擦参数与 `<torque_ripple>` 齿槽参数均直接包含在 URDF 中）。[DM 配置](../rebotarm_dm.yaml) 统一采用 MIT 控制，并通过 `calibration_dir` 加载该 URDF 作为重力、RNEA 动力学、摩擦与齿槽前馈模型。
