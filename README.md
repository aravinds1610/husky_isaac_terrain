# husky_isaac_terrain

A Clearpath **Husky A300** in **NVIDIA Isaac Sim 6.2**, driven by the real robot's ROS 2 Jazzy navigation stack (husky-bot) and its **GAFN fusion model (model D, "AISENS")**. The goal: test terrain navigation through an obstacle field in simulation, with the same code that runs on the robot.

![Husky A300 driven by Nav2 through the obstacle field: Isaac Sim chase camera (left), RViz with LiDAR, depth and costmap (right)](docs/images/nav_run.gif)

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

**You need:** Ubuntu 24.04, ROS 2 Jazzy, an NVIDIA GPU (tested on an 8 GB RTX 4060 Laptop), and Isaac Sim 6.2 installed so that `~/isaacsim/python.sh` exists (a symlink to the install folder is enough). The scripts use that path.

**Model D weights are not public.** `model_d/model.pth` and `memory_bank.pt` are git-ignored, so without them you run the stack with geometry-only obstacle detection (step 6), and the tests that need the weights are skipped.

```bash
# 1. ROS dependencies. rosdep reports husky_description and husky_base as missing:
#    they are used only on the real robot, so ignore those two.
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths ros_ws/src --ignore-src -r -y

# 2. Clearpath's robot description (cloned into third_party/ at the tested commit)
robot/setup_third_party.sh

# 3. Robot model: xacro -> robot/a300.urdf -> robot/usd/ (Isaac Sim, headless)
robot/gen_urdf.sh
~/isaacsim/python.sh scripts/import_robot.py

# 4. World: build it, check every gap fits the robot, render the reference views
~/isaacsim/python.sh scripts/build_world.py     # -> worlds/terrain.usd
~/isaacsim/python.sh scripts/check_world.py     # exit 0 = all world checks pass
~/isaacsim/python.sh scripts/render_views.py    # -> renders/*.png (the tests use renders/oak_pov.png)

# 5. Build the ROS workspace and source it (in every new terminal)
(cd ros_ws && colcon build --symlink-install)
source ros_ws/install/setup.bash

# 6. Run: Isaac (ChaseCam view) + RViz; Nav2 drives from spawn to goal
MODEL=model:=false scripts/watch_nav.sh         # without the weights: no model D
scripts/watch_nav.sh                            # with the weights in model_d/

# 7. Tests (run after step 4; they read worlds/terrain.usd and renders/oak_pov.png)
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests                # model D + sim/stack contracts
python3 -m pytest ros_ws/src/husky_isaac_bridge/test
```

Run steps 1–5 once. `watch_nav.sh` starts the sim, the full stack and `nav_check.py`. The check sends the goals in 25 m legs and judges each leg against Isaac's ground truth: distance to the goal, closest approach to any obstacle, and localization error. Results land in `/tmp/husky_watch/` (`check.log`, `nav_path.png`).

## Results

- **Navigation:** Nav2 crosses the field from spawn to goal: 6/6 legs, no contact, 0.26–0.72 m from each goal.
- **Speed:** the sim runs at about 1.2× real time with the full stack. Physics and model D run on the CPU, which leaves the 8 GB GPU to rendering.
- **Model D:** it labels the ground correctly from sim images. It takes about 2 s per frame on the CPU, so masks arrive about every 2 s.

Frames from a full spawn-to-goal run (Isaac chase camera on the left, RViz on the right):

![Crossing the rock field](docs/images/nav_run_1.jpg)
![Passing close to a rock](docs/images/nav_run_2.jpg)
![Open ground between rock clusters](docs/images/nav_run_3.jpg)

Model D's mask on the OAK-D image: green is drivable, red is everything else. The rock top in the corner is marked drivable, as noted under Known limits.

![Model D mask overlay](docs/images/model_d_mask.jpg)

What went wrong on the way, and how each problem was found and fixed, is in [docs/PHASE4_ISSUES.md](docs/PHASE4_ISSUES.md).

## Sim-only adaptations

- **Turning:** the sim skid-steer turns poorly (wheel slip in PhysX). `base_controller` closes the loop on the IMU's yaw rate. The EKF takes yaw rate from the IMU, not the wheels.
- **Localization:** SLAM is off; a static map→odom transform is used, because open-field SLAM drifted 1 m. The global costmap is a 60 m rolling window.
- **Clouds:** they are made ground-relative, because the 2-D EKF loses tilt on hills.
- **Trees:** branches are visual only (no collider), but the costmaps treat branches below 1.09 m as obstacles, as the real robot must.

## Known limits

- The Mid-360 is an approximation: 40 fixed scan lines, not Livox's rosette pattern, and no range noise. Depth is exact, with no stereo noise.
- Model D marks rock tops as drivable and never labels anything non-drivable; obstacles come from geometry.
- Localization drifts about 0.5–0.9% of the distance driven (FAST-LIO + EKF): a known issue.
- Radar (the model's third input) is not simulated.

## Licence

The code written for this project (`scripts/`, `robot/`, `tests/`, `docs/` and `ros_ws/src/husky_isaac_bridge`) is under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Packages in `ros_ws/src/` that come from other projects keep their own licences; the root `LICENSE` does not relicense them.

| Package | Licence | Source |
| --- | --- | --- |
| `fast_lio` | **GPL-2.0** ([its LICENSE](ros_ws/src/fast_lio/LICENSE); its package.xml says BSD, the LICENSE file applies) | FAST-LIO, HKU MARS Lab |
| `livox_ros_driver2` (message definitions only) | MIT | Livox-SDK/livox_ros_driver2 |
| `m-explore-ros2` | BSD ([its LICENSE](ros_ws/src/m-explore-ros2/LICENSE)), Copyright (c) 2015-2016, Carlos Alvarez | m-explore-ros2 |
| `husky_bringup`, `aisens_projection` | Apache-2.0 | husky-bot |
| `husky_navigation`, `aisens_inference`, `model_d/config_used.py` | none declared: the husky-bot authors keep all rights; ask them before reusing | husky-bot |

`robot/a300.urdf.xacro` uses, and the generated `robot/a300.urdf` contains, Clearpath Robotics' `clearpath_common` description (BSD-3-Clause, Copyright (c) 2023, clearpathrobotics). The Isaac Sim assets (trees, rocks, ground material, sky) are loaded from NVIDIA's servers and not redistributed here; their use falls under the Isaac Sim licence. The model D weights are not in this repository.
