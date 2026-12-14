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
- m-explore-ros2/explore/src/explore.cpp (phase 4d): taken from ~/husky_nav_ws_sim (the Gazebo worktree): a frontier
  whose centroid lies under the robot is aimed at its farthest point (or blacklisted), else Nav2 reports the goal
  reached without moving and explore_lite resends it forever. The worktree's 5 differing launch files differ only in
  docstring formatting: not ported.
- husky_navigation/launch/livox_slam_launch.py (phase 4b): new launch argument scan_cloud (default
  /cloud_registered_body = unchanged). The sim passes /cloud_ground_relative (husky_isaac_bridge ground_relative_cloud)
  because the flat base_footprint slice turns the sim's hills into walls in /scan.
- husky_isaac_bridge/config/navigation_params_sim.yaml (phase 4c): copy of husky_navigation navigation_params.yaml;
  only the global costmap changes (60 m rolling window, no static layer). In open field slam_toolbox's map covers
  only cells where beams hit something, so the robot was never inside /map and the static layer left it out of
  the costmap: Nav2 aborted every goal ("Start Coordinates ... outside bounds"). Passed as params_file:=.
