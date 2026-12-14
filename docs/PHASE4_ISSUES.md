# Phase 4: issues found while bringing Nav2 into the sim

Status as of 2026-12-14 (evening). "Fixed" means a check that failed before now passes; the check is named.

## Result

Nav2 crosses the obstacle field from spawn (-44, -44) to goal (44, 44) in 25 m legs, at 1.2x real time. The last run (run 7) passed all 6 legs with no contact, 0.26–0.72 m from each goal (`scripts/nav_check.py`). Video of run 5 (before the turning fix): `renders/live/nav_run5_screen.mp4` (git-ignored, local only).

## Open

1. **Localization drift 0.5–0.7% of distance:** the EKF is 0.60 m off after about 110 m in run 6 and 0.92 m after about 128 m in run 7. Both are within FAST-LIO's measured 0.6–0.9%. Run 7 (with yaw feedback, and the EKF taking yaw rate from the IMU only) drifted more. The EKF takes position from FAST-LIO, so run-to-run variation or the harder turning shaking the LiDAR are the likelier causes; not isolated (one run each).
2. **Model D is slow at full sim speed:** about 2 s per frame on the CPU (0.41 masks per sim second), competing with CPU physics. On the GPU it is worse (4.5–7.4 s), because rendering at 1.2x keeps the GPU busy.
3. **Model D limits:**
   - it marks rock tops as drivable (1.26% of drivable points sit inside obstacle footprints);
   - it never labels anything non-drivable in range;
   - obstacles therefore come from depth/LiDAR geometry.
4. **Low branches are visual only in the sim** (no collider), but the costmaps treat branches below 1.09 m as obstacles, as the real robot must.
5. **FAST-LIO segfaults at every shutdown** (upstream; harmless at exit).

## Fixed

The per-phase check scripts named below (base/odom/ekf/perception checks) were removed in the cleanup after phase 4; they are in git history at commit 234cb91.

| Problem | Cause | Fix | Check |
| --- | --- | --- | --- |
| No `/imu/data` | `imu_link` under `base_link`, not a rigid body | parent `chassis_link` | check_world rigid-body check |
| Odometry 0.15 m for 4 m | Isaac wraps wheel angles to ±π | unwrap per wheel | odom_check, unit test |
| Turns at 18–29% of command | skid-steer slip in PhysX | `wheel_separation_multiplier` 3.45 | odom_check spin |
| `base_footprint` 0.30 m above ground | Clearpath macro | moved in `gen_urdf.sh` | test_sim_contracts |
| Empty `/oak/points` | best-effort `image_proc` lost large images | own RELIABLE `depth_to_points` | perception_check |
| Hills as walls in `/scan` and voxels | tilt in a 2-D EKF | ground-relative clouds | perception_check 100% |
| Goals "outside bounds", 1 m SLAM drift | open-field SLAM | rolling global costmap, static map→odom | nav_check |
| Invisible walls at trees (Tree_29/71/27) | colliders built from leaf PointInstancer prototypes, which sit at ground level in prototype space | colliders skip instancer meshes; layout unchanged | check_world, nav_check (waypoint 5 clearance 0 → 2.04 m) |
| Mask 2–3 s late and out of sync in RViz | model D on the GPU beside Isaac: 2.3–3.2 s per frame | model D on the CPU (300 ms, 8 threads); `/perception/overlay` shows each mask on its own frame | speed runs |
| One mask a minute on the CPU | `fusion_node`: every new frame restarted the sync timeout (also affects the robot) | keep the first wait start | speed run: 2.34 masks per sim second |
| Sim 0.29× real time | 60 renders per sim second for 10 Hz sensors | `run_sim.py --render-hz` default 30 | sensors unchanged; EKF check passes |
| Nodes printed a traceback on Ctrl-C | no shutdown handling | catch it, exit 0 | manual Ctrl-C test |
| Robot scraped Rock_128 | DWB's `BaseObstacle` critic checks only the robot's centre: the box corners (0.61 m) passed obstacles the centre (0.35 m) cleared | `ObstacleFootprint` critic (applies to the robot too) | run 5, waypoint 3: 0.24 m clearance |
| Robot stuck under Tree_71's branches ("no valid trajectories") | the global costmap had no camera layer, so the planner routed under branches that only the local costmap saw | camera voxel layer in the global costmap too | run 5, waypoint 2: passed |
| Sim 0.39x real time (GPU 65–95% busy) | PhysX defaults to GPU dynamics, which competes with rendering for one robot | CPU physics baked into the world | full stack 1.23x; base, odometry, EKF checks pass |
| Wheel odometry 30 Hz instead of 50 | `/clock` once per rendered frame (30 Hz) caps sim-time timers | `/clock` every physics step (240 Hz) | odom_check 50.0 Hz |
| Robot drove into a juniper bush (Tree_66) | DWB and the velocity smoother planned turns at 2.0 rad/s², but the base accelerates its turn rate at only 1.0 (`control.yaml`): commanded 1.0 rad/s, got 0.10–0.72. Also 0.8 m/s left too little time | turning limits 1.0 everywhere; max speed back to the real 0.5 m/s | run 6: juniper passed at 4.6 m |
| Robot grazed low rocks; lethal cells inside its own footprint in 13% of costmaps | the sim skid-steer barely turns while driving: wheels hit their targets but slip (0.3 rad/s at 0.3–0.5 m/s gave 0.04), and no command beat about 0.45 rad/s. A replay showed all 12 overlap episodes started in such turns | `base_controller` yaw-rate feedback on the IMU gyro (sim only; the multiplier stays as feed-forward); the EKF takes yaw rate from the IMU, not the wheels | calibration arcs 72–109% of commanded (was 12–48%); run 7: 6/6 legs, no contact |
