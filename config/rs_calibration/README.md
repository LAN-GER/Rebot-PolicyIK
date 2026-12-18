# B601-RS 辨识文件

此目录仅需存放一个参数辨识后的 RS URDF 文件（当前为 `ReBot_Arm_RS_identified_rs_20261215_152724.urdf`，辨识惯量、质心、`<dynamics friction="..."/>` 摩擦参数与 `<torque_ripple>` 齿槽参数均直接包含在 URDF 中）。[RS 配置](../rebotarm_rs.yaml) 统一采用 MIT 控制，并通过 `calibration_dir` 加载该 URDF 作为重力、RNEA 动力学、摩擦与齿槽前馈模型。
