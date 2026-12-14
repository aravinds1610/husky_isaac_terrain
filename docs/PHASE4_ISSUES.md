# Phase 4: issues found while bringing Nav2 into the sim

Status as of 2026-12-14. "Fixed" means a check that failed before now passes; the check is named.

## Result

Nav2 crosses the obstacle field from spawn (-44, -44) to goal (44, 44) in 25 m legs. The last run reached all 6 goals within 0.48–0.81 m of the true pose (`scripts/watch_nav.sh`, judged by `scripts/nav_check.py`). One leg failed on a scrape with a rock (open issue 1).

## Open

1. **Scrape with a mapped rock (Rock_128, waypoint 3).** The rock was lethal in the local costmap and the robot's footprint still overlapped it. Localization error was 0.10 m, so drift is ruled out. Candidates:
   - low rocks beside the robot are invisible to the LiDAR within about 3.5 m (the Mid-360 looks only 7° down) and outside the camera's view;
   - DWB predicts turns the skid-steer base does not make exactly (`wheel_separation_multiplier` 3.45 is still about 13% off).

   Next test: replay a bag of the approach and see when the rock enters the costmap.
2. **Sim speed about 0.4× real time** with the full stack, even with the GPU free of model D. The GPU stays 65–95% busy from Isaac alone (RTX LiDAR, 1280×800 camera, physics on the GPU). Next test: time physics against rendering.
3. **Model D limits:**
   - it marks rock tops as drivable (1.26% of drivable points sit inside obstacle footprints);
   - it never labels anything non-drivable in range;
   - obstacles therefore come from depth/LiDAR geometry.
4. **Close passes:** 0.20 and 0.37 m at 0.8 m/s. A larger inflation radius would trade against the 2.5 m gaps.
5. **FAST-LIO segfaults at every shutdown** (upstream; harmless at exit).

## Fixed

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
