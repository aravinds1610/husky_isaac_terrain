# husky_isaac_terrain

Husky A300 in **Isaac Sim 6.2** with the husky-bot navigation stack and the **GAFN fusion model (model D, "AISENS")**, for terrain navigation through an obstacle field. Isaac replaces only the robot and its sensors; the ROS 2 stack above it is the real robot's code.

## Layout

| Path | Contents |
| --- | --- |
| `robot/` | A300 URDF/xacro (OAK-D and Livox at the real robot's calibrated poses), USD, approximate Mid-360 LiDAR profile |
| `scripts/` | Headless Isaac scripts: build, check, run and drive the world, and record from it |
| `worlds/` | `terrain.usd` (obstacle field) and the scripted test route |
| `model_d/` | Model D config; weights (`model.pth`, `memory_bank.pt`) are git-ignored, copy them from the husky project |
| `ros_ws/src/` | husky-bot packages (FAST-LIO, Nav2 config, `aisens_*`, explore_lite) plus `husky_isaac_bridge`; see `PROVENANCE.md` for every sim-specific change |
| `tests/` | Unit tests for model D and the sim/stack interface contracts |

## Quick start

Source ROS 2 Jazzy first.

```bash
~/isaacsim/python.sh scripts/build_world.py     # -> worlds/terrain.usd
~/isaacsim/python.sh scripts/check_world.py     # exit 0 = all checks pass
~/isaacsim/python.sh scripts/run_sim.py         # OAK-D 1280x800 + /clock on ROS 2
cd ros_ws && colcon build --symlink-install
scripts/lio_drive_test.sh OUTDIR 240 --drive --drive-dist 40   # FAST-LIO vs ground truth
scripts/watch_nav.sh                            # Isaac (ChaseCam view) + RViz, Nav2 drives spawn -> goal
.venv/bin/python -m pytest tests -v
```

`run_sim.py` renders 30 frames per sim second by default. Physics and model D run on the CPU, which leaves the GPU to Isaac's rendering: the full stack runs at about 1.2x real time.

## Topics

- `/oak/rgb/image_raw`, `/oak/rgb/camera_info`, `/oak/stereo/image_raw` (depth, 32FC1 metres), all with RELIABLE QoS
- Livox `CustomMsg` and IMU through `isaac_to_livox`, the same format FAST-LIO reads on the real robot

## Status

- **Done:** world, A300 import, OAK-D at the real pose, simulated Mid-360 + IMU, FAST-LIO with the real config, model D on live sim data.
- **Phase 4, Nav2 drives the robot:**
  - 4a: base controller (`cmd_vel` → wheels, wheel odometry), platform IMU, EKF, twist_mux
  - 4b: model D → `aisens_projection` → semantic costmap, `/scan`
  - 4c: Nav2 to goals through the obstacles: 6/6 goals reached at 1.2x real time; occasional grazes of low rocks still open
  - 4d: port fixes from the Gazebo worktree
  - Issues found and fixed, plus the open ones: [docs/PHASE4_ISSUES.md](docs/PHASE4_ISSUES.md)
- **Later:** radar.

## Known limits

- The Mid-360 is an approximation: 40 fixed scan lines, not Livox's rosette pattern, and no range noise.
- Depth is exact render depth, with no stereo noise.
- `scripts/drive.py` is a test harness that steers from the true pose; it is not navigation.
- SLAM is off in the sim (static map -> odom). Tree branches are visual only: no collider.
