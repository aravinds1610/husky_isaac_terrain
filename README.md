# husky_isaac_terrain

A Clearpath **Husky A300** in **NVIDIA Isaac Sim 6.2**, driven by the real robot's ROS 2 Jazzy navigation stack (husky-bot) and its **GAFN fusion model (model D, "AISENS")**. The goal: test terrain navigation through an obstacle field in simulation, with the same code that runs on the robot.

Isaac replaces only the robot and its sensors. Everything above them (FAST-LIO, the EKF, model D, Nav2) is the robot's code, with each sim-specific change listed in [`ros_ws/src/PROVENANCE.md`](ros_ws/src/PROVENANCE.md).

## How it fits together

```text
Isaac Sim (worlds/terrain.usd)                 husky_isaac_bridge              robot stack (unchanged code)
  A300 + wheels  <- /joint_command ---------- base_controller <- cmd_vel ---- Nav2 (DWB, rolling costmaps)
                 -> /joint_states ----------> wheel odometry  -> EKF <------- FAST-LIO <- Livox CustomMsg
  Mid-360 LiDAR  -> /livox/points_raw ------> isaac_to_livox  ------------------^
  OAK-D RGB/depth-> /oak/rgb, /oak/stereo --> depth_to_points -> voxel layers
                                              model D (CPU) -> /perception/mask -> semantic layer
  platform IMU   -> /imu/data, /clock (240 Hz)
```

- **World:** a 100 × 100 m hilly field with 90 trees, 140 rocks and 10 fences, built by `scripts/build_world.py`. Spawn is at (−44, −44), the goal at (44, 44). `check_world.py` proves every gap fits the robot and a route exists.
- **Robot:** the official A300 description, with the OAK-D and Livox Mid-360 at the real robot's calibrated poses.
- **`husky_isaac_bridge`:** the sim stand-ins for the robot's drivers:
  - `base_controller` replaces ros2_control's diff_drive;
  - `isaac_to_livox` converts the LiDAR to the Livox driver's format;
  - `depth_to_points` and `ground_relative_cloud` turn depth into point clouds;
  - `mask_overlay` draws each mask on its camera frame;
  - launch files for the stack and RViz.

## Quick start

Source ROS 2 Jazzy. The model D weights (`model_d/model.pth`, `memory_bank.pt`) are git-ignored; copy them from the husky project.

```bash
cd ros_ws && colcon build --symlink-install && cd ..
~/isaacsim/python.sh scripts/build_world.py     # -> worlds/terrain.usd
~/isaacsim/python.sh scripts/check_world.py     # exit 0 = all world checks pass
scripts/watch_nav.sh                            # Isaac (ChaseCam view) + RViz; Nav2 drives spawn -> goal
.venv/bin/python -m pytest tests                # model D + sim/stack contracts
python3 -m pytest ros_ws/src/husky_isaac_bridge/test
```

`watch_nav.sh` starts the sim, the full stack and `nav_check.py`. The check sends the goals in 25 m legs and judges each leg against Isaac's ground truth: distance to the goal, closest approach to any obstacle, and localization error.

## Results

- **Navigation:** Nav2 crosses the field from spawn to goal: 6/6 legs, no contact, 0.26–0.72 m from each goal.
- **Speed:** the sim runs at about 1.2× real time with the full stack. Physics and model D run on the CPU, which leaves the 8 GB GPU to rendering.
- **Localization:** FAST-LIO plus the EKF drift 0.5–0.9% of the distance driven.
- **Model D:** it labels the ground correctly from sim images. It takes about 2 s per frame on the CPU, so masks arrive about every 2 s.

What went wrong on the way, and how each problem was found and fixed, is in [docs/PHASE4_ISSUES.md](docs/PHASE4_ISSUES.md). The fixes that also apply to the real robot are marked there.

## Sim-only adaptations

- **Turning:** the sim skid-steer turns poorly (wheel slip in PhysX). `base_controller` closes the loop on the IMU's yaw rate. The EKF takes yaw rate from the IMU, not the wheels.
- **Localization:** SLAM is off; a static map→odom transform is used, because open-field SLAM drifted 1 m. The global costmap is a 60 m rolling window.
- **Clouds:** they are made ground-relative, because the 2-D EKF loses tilt on hills.
- **Trees:** branches are visual only (no collider), but the costmaps treat branches below 1.09 m as obstacles, as the real robot must.

## Known limits

- The Mid-360 is an approximation: 40 fixed scan lines, not Livox's rosette pattern, and no range noise. Depth is exact, with no stereo noise.
- Model D marks rock tops as drivable and never labels anything non-drivable; obstacles come from geometry.
- **Later:** radar (the model's third input).
