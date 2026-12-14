"""Run the world with ROS 2 publishing: OAK-D colour, depth, camera info and the sim clock.
(The graph lives in ros_graph.py and is normally already saved in the world file.)

Run:  ~/isaacsim/python.sh scripts/run_sim.py [--headless] [--duration SECONDS]
      (source ROS 2 Jazzy first; topics match the Gazebo sim and the real depthai driver)

Topics (frame oak_rgb_camera_optical_frame, 1280x800, rate CAM_HZ in ros_graph.py):
  /oak/rgb/image_raw     sensor_msgs/Image rgb8
  /oak/stereo/image_raw  sensor_msgs/Image 32FC1 depth in metres (distance to image plane)
  /oak/rgb/camera_info   sensor_msgs/CameraInfo
  /clock                 rosgraph_msgs/Clock (sim time, every physics frame)
"""
import argparse
import os
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--duration", type=float, default=0.0, help="wall seconds to run, 0 = until closed")
ap.add_argument("--width", type=int, default=0, help="override camera width for this run only")
ap.add_argument("--height", type=int, default=0, help="override camera height for this run only")
ap.add_argument("--gate-step", type=int, default=0,
                help="test: rate-limit via the render pipeline's IsaacSimulationGate step (NVIDIA "
                     "camera_periodic.py pattern) instead of the helpers' frameSkipCount")
ap.add_argument("--render-hz", type=int, default=30,
                help="rendered frames per sim second (physics stays 240 Hz; the world file is baked for 60). "
                     "30 (default): camera and LiDAR keep 10 Hz and ~1525 points per scan; with GPU physics the "
                     "full stack ran 0.41x real time instead of 0.29x (now CPU physics: 1.23x). Below 30 does "
                     "not help: Isaac still steps 1/30 s per frame (10 gave 30 Hz camera output)")
ap.add_argument("--physics", choices=("world", "cpu", "gpu"), default="world",
                help="PhysX dynamics + broadphase device for this run (in memory). world = as the world file says")
ap.add_argument("--drive", action="store_true",
                help="scripted drive along worlds/drive_route.json (written by check_world.py), steered "
                     "with the ground-truth pose; logs the true Livox IMU pose to --gt-csv")
ap.add_argument("--drive-start", type=float, default=15.0, help="sim seconds parked before driving")
ap.add_argument("--drive-dist", type=float, default=40.0, help="metres of the route to drive")
ap.add_argument("--speed", type=float, default=0.5, help="m/s")
ap.add_argument("--gt-csv", default="", help="ground-truth log: sim time, IMU x y z qw qx qy qz (without --drive: log only)")
args, _ = ap.parse_known_args()

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 800})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import omni.timeline  # noqa: E402
from ros_graph import GRAPH_PATH, IMU_GRAPH_PATH, create_ros_graph  # noqa: E402

for ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.rtx.nodes", "isaacsim.sensors.physics.nodes"):
    app_utils.enable_extension(ext)
app.update()

WORLD = Path(__file__).resolve().parent.parent / "worlds" / "terrain.usd"
ok, stage = stage_utils.open_stage(str(WORLD))
if not ok:
    print("[run] could not open world"); sys.stdout.flush(); os._exit(1)

# The world normally carries the ROS 2 graph (baked in by build_world.py). Build it here only
# when it is missing, so there is never a second set of publishers.
if stage.GetPrimAtPath(GRAPH_PATH).IsValid() and stage.GetPrimAtPath(IMU_GRAPH_PATH).IsValid():
    print(f"[run] using the ROS 2 graph baked into the world ({GRAPH_PATH})")
else:
    cam, res = create_ros_graph(stage)
    print(f"[run] world had no ROS 2 graph: created {GRAPH_PATH} for {cam} {res[0]}x{res[1]}")

if args.width and args.height:  # in-memory override, the world file keeps its resolution
    import omni.graph.core as og
    og.Controller.attribute(f"{GRAPH_PATH}/renderProduct.inputs:width").set(args.width)
    og.Controller.attribute(f"{GRAPH_PATH}/renderProduct.inputs:height").set(args.height)
    print(f"[run] camera resolution overridden to {args.width}x{args.height} for this run")

if args.render_hz != 60:  # differs from the world file's 60: in-memory: app dt and the camera helpers' skip count follow the render rate
    import omni.graph.core as og
    from isaacsim.core.rendering_manager import RenderingManager
    from ros_graph import CAM_HZ
    if args.render_hz % CAM_HZ:
        print(f"[run] --render-hz must be a multiple of {CAM_HZ}"); sys.stdout.flush(); os._exit(1)
    RenderingManager.set_dt(1.0 / args.render_hz)
    for n in ("rgb", "depth", "info"):
        og.Controller.attribute(f"{GRAPH_PATH}/{n}.inputs:frameSkipCount").set(args.render_hz // CAM_HZ - 1)
    print(f"[run] rendering {args.render_hz} frames per sim second (camera skip {args.render_hz // CAM_HZ - 1})")

if not args.headless:  # GUI: the viewport follows the robot through the world's ChaseCam (camera menu to switch)
    from omni.kit.viewport.utility import get_active_viewport
    chase = next((q.GetPath() for q in stage.Traverse() if q.GetName() == "ChaseCam"), None)
    vp = get_active_viewport()
    if chase is not None and vp is not None:
        vp.camera_path = chase
        print(f"[run] viewport camera: {vp.camera_path}")
    else:
        print("[run] ChaseCam or viewport not found: free viewport camera")

if args.physics != "world":
    from pxr import PhysxSchema
    scene = next(q for q in stage.Traverse() if q.HasAPI(PhysxSchema.PhysxSceneAPI))
    api = PhysxSchema.PhysxSceneAPI(scene)
    api.CreateEnableGPUDynamicsAttr(args.physics == "gpu")
    api.CreateBroadphaseTypeAttr("GPU" if args.physics == "gpu" else "MBP")
    print(f"[run] physics on the {args.physics.upper()}: {scene.GetPath()} enableGPUDynamics "
          f"{api.GetEnableGPUDynamicsAttr().Get()}, broadphase {api.GetBroadphaseTypeAttr().Get()}")

timeline = omni.timeline.get_timeline_interface()
timeline.play()
print("[run] playing" + (f" for {args.duration:.0f} s" if args.duration else ""))
sys.stdout.flush()
if args.gate_step:
    import omni.graph.core as og
    import omni.syntheticdata
    import omni.syntheticdata._syntheticdata as sd
    from omni.syntheticdata import SyntheticData
    for n in ("rgb", "depth", "info"):
        og.Controller.attribute(f"{GRAPH_PATH}/{n}.inputs:frameSkipCount").set(0)
    for _ in range(5):  # the render product and its gate nodes appear once the graph has ticked
        app.update()
    rp = og.Controller.attribute(f"{GRAPH_PATH}/renderProduct.outputs:renderProductPath").get()
    gates = {
        "rgb": SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.Rgb.name),
        "depth": SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.DistanceToImagePlane.name),
        "info": "PostProcessDispatch",
    }
    for name, rv in gates.items():
        path = SyntheticData._get_node_path(rv + "IsaacSimulationGate", rp)
        og.Controller.attribute(path + ".inputs:step").set(args.gate_step)
        print(f"[run] gate {name}: {path} step {og.Controller.attribute(path + '.inputs:step').get()}")
    sys.stdout.flush()

drive = None
if args.drive or args.gt_csv:
    from drive import RouteDriver
    # --gt-csv alone: log the true pose only, never drive (ROS commands the wheels via /joint_command)
    start = args.drive_start if args.drive else float("inf")
    drive = RouteDriver(stage, start, args.drive_dist, args.speed, args.gt_csv)
    app.update()
    drive.attach()

t0 = time.time()
while app.is_running():
    app.update()
    if drive is not None:
        drive.step()
    if args.duration and time.time() - t0 > args.duration:
        break
timeline.stop()
if drive is not None:
    drive.close()
print(f"[run] stopped after {time.time() - t0:.0f} s")
sys.stdout.flush()
os._exit(0)
