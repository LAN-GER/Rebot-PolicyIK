# B601-RS model provenance

The arm model and meshes derive from `LAN-GER/reBot-B601-RS-for-mujoco_sim`,
revision `1249cb6efdf393ba636056fc41df30dc6ba389aa`.

This directory contains the complete model inputs used by the Web application.
Local changes include PD actuators, gripper coupling and collision tuning,
arm material/wordmark meshes, and a table with three contact objects for manual
teleoperation and force feedback. Camera assemblies and automatic task markers
have been removed.

For this reach task, the source is the local B601-RS web model at commit
`f9f567d8998402feaa6b64615eb86c6887af88f3` (web_mujoco/models).
The mesh files are unchanged. The training copy of rs_arm.xml replaces
the torque actuators with force-limited MuJoCo position servos using
the source simulator's PD gains. reach.xml adds a floor and target marker.

The hardware SDK ships a collision-only MJCF derived from the same inputs.
`tools/build_sdk_collision.py` computes each collision STL's convex hull in
its original mesh frame. For each finger part it includes both extremes of
the slide travel before taking the hull, covering all intermediate openings
of the empty gripper. The six arm frames, floor and collision exclusions
come from rs_arm.xml and reach.xml.
