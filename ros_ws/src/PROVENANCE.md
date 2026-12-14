Packages copied unchanged from ~/husky-bot-main.zip (GitLab husky-bot, branch main, downloaded 2026-12-14):
aisens_inference, aisens_projection, fast_lio, livox_ros_driver2, husky_navigation, husky_bringup, m-explore-ros2.
Any sim-specific change made here is listed below.

Changes:
- aisens_inference/aisens_inference/fusion_node.py: new parameter rectify_lidar (default true = unchanged robot
  behaviour). The sim sets it false: its LiDAR is at the nominal mounting, and sim stamps would select the
  Dec 2025 correction period (1.5 deg, 5.7 cm).
- aisens_projection/config/oak_isaac.yaml: new, sim copy of oak_lr.yaml (32FC1 metres depth -> depth_scale 1.0, camera_info on /oak/rgb/camera_info).
- husky_isaac_bridge: new package (not from the zip): isaac_to_livox converts Isaac's RTX lidar cloud to livox_ros_driver2/CustomMsg.
- aisens_inference/aisens_inference/fusion_node.py: new parameter lidar_to_cam (16 values). When set, clouds are
  moved into the nominal mounting with that known transform (same idea as rectify_lidar). The sim sets it from
  its URDF, because the sim's Livox sits at the real URDF pose, which differs from T_LIDAR_TO_CAM by about 9 cm.
- husky_isaac_bridge/config/localization.yaml, twist_mux.yaml (phase 4a): copies of husky_nav_ws husky_control/config
  (not in the zip); only change: use_sim_time true. base_controller (new) replaces husky_velocity_controller
  (ros2_control diff_drive) with the same topics and control.yaml values; launch/base.launch.py starts the sim base.
