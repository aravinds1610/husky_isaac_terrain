"""The world's ROS 2 OmniGraph: OAK-D colour, depth, camera info and the sim clock.

Used by build_world.py (saved into worlds/terrain.usd, so File > Open + Play publishes) and by
run_sim.py (only if a world without the graph is loaded). Needs a running Kit app and the
isaacsim.ros2.bridge extension.

Topics (frame oak_rgb_camera_optical_frame, CAM_HZ (10 Hz) of sim time):
  /oak/rgb/image_raw     sensor_msgs/Image rgb8
  /oak/stereo/image_raw  sensor_msgs/Image 32FC1, metres (distance to image plane)
  /oak/rgb/camera_info   sensor_msgs/CameraInfo
  /clock                 rosgraph_msgs/Clock, every physics step (IMU_GRAPH_PATH): sim-time ROS timers fire at most
                         once per clock message, so a per-frame clock (30 Hz) capped base_controller's 50 Hz odometry
LiDAR + IMU (Livox MID-360 stand-in; frame livox_frame, as livox_ros_driver2 stamps both):
  /livox/points_raw      sensor_msgs/PointCloud2, one full 10 Hz scan, fields incl. intensity,
                         timestamp, emitter id (isaac_to_livox converts it to /livox/lidar CustomMsg)
  /livox/imu             sensor_msgs/Imu, every physics step (IMU_GRAPH_PATH, OnPhysicsStep)
Base (phase 4a; the real Husky's ros2_control topics are replaced by base_controller on top of these):
  /joint_command         sensor_msgs/JointState in: wheel velocity targets (rad/s) by joint name
  /joint_states          sensor_msgs/JointState out: every rendered frame
  /imu/data              sensor_msgs/Imu, platform IMU at imu_link, every physics step (the EKF's imu0)
"""
from pxr import Usd

GRAPH_PATH = "/World/ROS2"
IMU_GRAPH_PATH = "/World/ROS2_IMU"
LIDAR_FRAME = "livox_frame"
FRAME_ID = "oak_rgb_camera_optical_frame"
ARTICULATION_ROOT = "/World/Husky/Geometry/base_link/chassis_link"  # as drive.py / sim_check.py
RENDER_HZ = 60   # one rendered frame per physics step (dt 1/60)
CAM_HZ = 10      # as the Gazebo sim and the OAK-D driver config (1 Hz tried 2026-12-14: same loss)


def find_named(stage, name):
    return next((q for q in stage.Traverse(Usd.TraverseInstanceProxies()) if q.GetName() == name), None)


def find_camera(stage):
    return find_named(stage, "OakRGB")


def create_ros_graph(stage):
    """Create the graph in the currently open Kit stage. Returns the camera prim path."""
    import omni.graph.core as og
    import usdrt.Sdf

    cam = find_camera(stage)
    if cam is None:
        raise RuntimeError("OakRGB camera not in the stage")
    w, h = cam.GetCustomDataByKey("oak:resolution")
    lidar, imu, pimu = find_named(stage, "Mid360"), find_named(stage, "Imu"), find_named(stage, "PlatformImu")
    if lidar is None or imu is None or pimu is None:
        raise RuntimeError("Mid360 lidar, Imu or PlatformImu prim not in the stage")
    if not stage.GetPrimAtPath(ARTICULATION_ROOT).IsValid():
        raise RuntimeError(f"articulation root {ARTICULATION_ROOT} not in the stage")
    root = [usdrt.Sdf.Path(ARTICULATION_ROOT)]
    skip = RENDER_HZ // CAM_HZ - 1  # frames skipped between publishes
    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("tick", "omni.graph.action.OnPlaybackTick"),
                ("simTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("renderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("rgb", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                ("lidarRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("lidar", "isaacsim.ros2.bridge.ROS2RtxLidarHelper"),
                ("subJoints", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                ("artCtrl", "isaacsim.core.nodes.IsaacArticulationController"),
                ("pubJoints", "isaacsim.ros2.bridge.ROS2PublishJointState"),
            ],
            keys.CONNECT: [
                ("tick.outputs:tick", "renderProduct.inputs:execIn"),
                ("renderProduct.outputs:execOut", "rgb.inputs:execIn"),
                ("renderProduct.outputs:execOut", "depth.inputs:execIn"),
                ("renderProduct.outputs:execOut", "info.inputs:execIn"),
                ("renderProduct.outputs:renderProductPath", "rgb.inputs:renderProductPath"),
                ("renderProduct.outputs:renderProductPath", "depth.inputs:renderProductPath"),
                ("renderProduct.outputs:renderProductPath", "info.inputs:renderProductPath"),
                ("tick.outputs:tick", "lidarRP.inputs:execIn"),
                ("lidarRP.outputs:execOut", "lidar.inputs:execIn"),
                ("lidarRP.outputs:renderProductPath", "lidar.inputs:renderProductPath"),
                ("tick.outputs:tick", "subJoints.inputs:execIn"),
                ("tick.outputs:tick", "artCtrl.inputs:execIn"),
                ("subJoints.outputs:jointNames", "artCtrl.inputs:jointNames"),
                ("subJoints.outputs:velocityCommand", "artCtrl.inputs:velocityCommand"),
                ("tick.outputs:tick", "pubJoints.inputs:execIn"),
                ("simTime.outputs:simulationTime", "pubJoints.inputs:timeStamp"),
            ],
            keys.SET_VALUES: [
                ("renderProduct.inputs:cameraPrim", [usdrt.Sdf.Path(str(cam.GetPath()))]),
                ("renderProduct.inputs:width", int(w)),
                ("renderProduct.inputs:height", int(h)),
                ("rgb.inputs:type", "rgb"),
                ("rgb.inputs:topicName", "oak/rgb/image_raw"),
                ("rgb.inputs:frameId", FRAME_ID),
                ("rgb.inputs:frameSkipCount", skip),
                ("depth.inputs:type", "depth"),
                ("depth.inputs:topicName", "oak/stereo/image_raw"),
                ("depth.inputs:frameId", FRAME_ID),
                ("depth.inputs:frameSkipCount", skip),
                ("info.inputs:topicName", "oak/rgb/camera_info"),
                ("info.inputs:frameId", FRAME_ID),
                ("info.inputs:frameSkipCount", skip),
                ("lidarRP.inputs:cameraPrim", [usdrt.Sdf.Path(str(lidar.GetPath()))]),
                ("lidar.inputs:type", "point_cloud"),
                ("lidar.inputs:topicName", "livox/points_raw"),
                ("lidar.inputs:frameId", LIDAR_FRAME),
                ("lidar.inputs:selectedMetadata", ["Intensity", "Timestamp", "EmitterId"]),
                ("subJoints.inputs:topicName", "joint_command"),
                ("artCtrl.inputs:targetPrim", root),
                ("pubJoints.inputs:topicName", "joint_states"),
                ("pubJoints.inputs:targetPrim", root),
            ],
        },
    )
    og.Controller.edit(
        {"graph_path": IMU_GRAPH_PATH, "evaluator_name": "execution",
         # OnPhysicsStep only fires in an on-demand graph (it is then evaluated by each physics step)
         "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND},
        {
            keys.CREATE_NODES: [
                ("physicsStep", "isaacsim.core.nodes.OnPhysicsStep"),
                ("simTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ("readImu", "isaacsim.sensors.physics.IsaacReadIMU"),
                ("publishImu", "isaacsim.ros2.bridge.ROS2PublishImu"),
                ("readPImu", "isaacsim.sensors.physics.IsaacReadIMU"),
                ("publishPImu", "isaacsim.ros2.bridge.ROS2PublishImu"),
            ],
            keys.CONNECT: [
                ("physicsStep.outputs:step", "clock.inputs:execIn"),
                ("simTime.outputs:simulationTime", "clock.inputs:timeStamp"),
                ("physicsStep.outputs:step", "readImu.inputs:execIn"),
                ("readImu.outputs:execOut", "publishImu.inputs:execIn"),
                ("readImu.outputs:angVel", "publishImu.inputs:angularVelocity"),
                ("readImu.outputs:linAcc", "publishImu.inputs:linearAcceleration"),
                ("readImu.outputs:orientation", "publishImu.inputs:orientation"),
                ("simTime.outputs:simulationTime", "publishImu.inputs:timeStamp"),
                ("physicsStep.outputs:step", "readPImu.inputs:execIn"),
                ("readPImu.outputs:execOut", "publishPImu.inputs:execIn"),
                ("readPImu.outputs:angVel", "publishPImu.inputs:angularVelocity"),
                ("readPImu.outputs:linAcc", "publishPImu.inputs:linearAcceleration"),
                ("readPImu.outputs:orientation", "publishPImu.inputs:orientation"),
                ("simTime.outputs:simulationTime", "publishPImu.inputs:timeStamp"),
            ],
            keys.SET_VALUES: [
                ("readImu.inputs:imuPrim", [usdrt.Sdf.Path(str(imu.GetPath()))]),
                ("readImu.inputs:readGravity", True),
                ("readImu.inputs:useLatestData", True),
                ("publishImu.inputs:topicName", "livox/imu"),
                ("publishImu.inputs:frameId", LIDAR_FRAME),
                ("readPImu.inputs:imuPrim", [usdrt.Sdf.Path(str(pimu.GetPath()))]),
                ("readPImu.inputs:readGravity", True),
                ("readPImu.inputs:useLatestData", True),
                ("publishPImu.inputs:topicName", "imu/data"),
                ("publishPImu.inputs:frameId", "imu_link"),
            ],
        },
    )
    return cam.GetPath(), (int(w), int(h))
