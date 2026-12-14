"""The real fusion_node, end to end on sim-style messages (ROS_DOMAIN_ID 77, see conftest)."""
import os
import threading
import time

import numpy as np
import pytest

from conftest import CORE, MODEL_DIR, ROOT, needs_weights
from test_model_d import SIM_FRAME, synthetic_body_cloud

SIM_STAMP = 12.3  # sim time: seconds since Play


def test_sim_stamp_would_pick_a_real_robot_correction(aisens):
    """Why the sim sets rectify_lidar false: with a sim stamp, rectify_lidar applies the Dec 2025 mounting
    correction to points that are already at the nominal mounting."""
    calibration = aisens[2]
    pts = np.array([[10.0, 0.0, -1.0, 20.0], [5.0, 2.0, 0.0, 20.0]], np.float32)
    moved = np.abs(calibration.rectify_lidar(pts, SIM_STAMP)[:, :3] - pts[:, :3]).max()
    assert moved > 0.05, f"correction moved points only {moved:.3f} m"


def pointcloud2_xyzinormal(points, stamp, frame="body"):
    """PointCloud2 laid out like PCL PointXYZINormal (what FAST-LIO publishes on /cloud_registered_body)."""
    from sensor_msgs.msg import PointCloud2, PointField
    F = PointField.FLOAT32
    layout = [("x", 0), ("y", 4), ("z", 8), ("intensity", 32), ("normal_x", 16), ("normal_y", 20),
              ("normal_z", 24), ("curvature", 36)]
    buf = np.zeros((len(points), 12), np.float32)  # 48-byte points
    for col, (_, off) in enumerate(layout):
        buf[:, off // 4] = points[:, col]
    msg = PointCloud2()
    msg.header.frame_id = frame
    msg.header.stamp.sec, msg.header.stamp.nanosec = int(stamp), int(round((stamp % 1) * 1e9))
    msg.fields = [PointField(name=n, offset=o, datatype=F, count=1) for n, o in layout]
    msg.height, msg.width, msg.point_step = 1, len(points), 48
    msg.row_step = 48 * len(points)
    msg.is_dense = True
    msg.data = buf.tobytes()
    return msg


@pytest.fixture(scope="module")
def ros():
    import rclpy
    os.environ["AMENT_PREFIX_PATH"] = f"{ROOT}/ros_ws/install/aisens_inference:" + os.environ.get("AMENT_PREFIX_PATH", "")
    params = ROOT / "ros_ws/src/husky_isaac_bridge/config/fusion_isaac.yaml"  # the sim's real parameters
    rclpy.init(args=["--ros-args", "--params-file", str(params),
                     "-p", f"model_dir:={MODEL_DIR}", "-p", f"core_path:={CORE}"])
    yield rclpy
    rclpy.shutdown()


@needs_weights
def test_fusion_node_end_to_end(ros, fk):
    """Image (1280x800 rgb8, sim frame) + body cloud in, /perception/mask out, meeting the projection
    contract: mono8 0/255, same size and header as the image (Table B.1). The LiDAR reaches the model
    moved into the nominal mounting by lidar_to_cam (config/fusion_isaac.yaml), not by a period correction."""
    import cv2
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    from aisens_inference.fusion_node import FusionNode

    node = FusionNode()
    seen = []
    orig = node.make_lidar
    node.make_lidar = lambda arr, num_points: (seen.append(arr.copy()), orig(arr, num_points=num_points))[1]

    io = ros.create_node("fusion_test_io")
    rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    pub_img = io.create_publisher(Image, "/oak/rgb/image_raw", rel)
    from sensor_msgs.msg import PointCloud2
    pub_lid = io.create_publisher(PointCloud2, "/cloud_registered_body", rel)
    masks = []
    io.create_subscription(Image, "/perception/mask", masks.append, rel)

    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    ex.add_node(io)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    rgb = cv2.cvtColor(cv2.imread(str(SIM_FRAME)), cv2.COLOR_BGR2RGB)
    img = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", step=rgb.shape[1] * 3,
                data=rgb.tobytes())
    img.header.frame_id = "oak_rgb_camera_optical_frame"
    cloud = synthetic_body_cloud(fk)
    try:
        t_end = time.time() + 90
        stamp = SIM_STAMP
        while not masks and time.time() < t_end:
            for dt in (-0.3, -0.1, 0.0):
                pub_lid.publish(pointcloud2_xyzinormal(cloud, stamp + dt))
            img.header.stamp.sec, img.header.stamp.nanosec = int(stamp), int(round((stamp % 1) * 1e9))
            pub_img.publish(img)
            time.sleep(1.0)
            stamp += 1.0
        assert masks, "no /perception/mask within 90 s"
        m = masks[0]
        data = np.frombuffer(bytes(m.data), np.uint8)
        print(f"\n[node] mask {m.width}x{m.height} {m.encoding}, floor {100 * (data > 0).mean():.1f} %")
        assert (m.encoding, m.width, m.height, m.step) == ("mono8", 1280, 800, 1280)
        assert m.header.frame_id == "oak_rgb_camera_optical_frame"
        sent = int(m.header.stamp.sec) + m.header.stamp.nanosec * 1e-9
        assert abs(((sent - SIM_STAMP) + 0.5) % 1.0 - 0.5) < 1e-6, "mask stamp is not an image stamp"
        assert set(np.unique(data)) <= {0, 255}
        assert seen, "LiDAR never reached the model"
        got = seen[0][:, :4]
        assert got.shape[0] == 3 * len(cloud), f"window held {got.shape[0]} points, expected 3 clouds"
        fix = node.lidar_fix
        assert fix is not None, "lidar_to_cam from fusion_isaac.yaml not applied"
        want = cloud[:, :4].copy()
        want[:, :3] = want[:, :3] @ fix[:3, :3].T + fix[:3, 3]
        assert np.allclose(got[: len(cloud)], want, atol=1e-5), "LiDAR not moved into the nominal mounting"
    finally:
        ex.shutdown()
        node.destroy_node()
        io.destroy_node()
