"""depth_to_points: pinhole back-projection and the PointCloud2 layout."""
import numpy as np
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Header

from husky_isaac_bridge.depth_to_points import depth_to_xyz, xyz_cloud

K = [761.45, 0, 640, 0, 761.45, 400, 0, 0, 1]


def test_flat_wall_back_projects():
    d = np.full((800, 1280), 3.0, np.float32)
    P = depth_to_xyz(d, K, 4, 0.2, 8.0)
    assert P.shape == (200 * 320, 3) and np.allclose(P[:, 2], 3.0)
    corner = P[0]  # pixel (0, 0): x = (0 - cx) z / fx
    assert np.isclose(corner[0], -640 * 3 / 761.45) and np.isclose(corner[1], -400 * 3 / 761.45)


def test_invalid_depth_dropped():
    d = np.full((8, 8), np.inf, np.float32)
    d[0, 0], d[0, 4], d[4, 4] = 1.0, 0.1, 9.0  # valid, too near, too far
    assert len(depth_to_xyz(d, K, 4, 0.2, 8.0)) == 1


def test_cloud_round_trip():
    P = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    back = pc2.read_points_numpy(xyz_cloud(Header(frame_id="f"), P), field_names=("x", "y", "z"))
    assert np.allclose(back, P)


def test_tilted_ground_becomes_flat_and_a_rock_keeps_its_height():
    """Ground seen while the robot is pitched 8 deg (it rises 0.14 m per metre) must come out near z = 0."""
    from husky_isaac_bridge.ground_relative_cloud import height_above_local_ground
    x, y = np.meshgrid(np.arange(1.6, 5, 0.05), np.arange(-1.5, 1.5, 0.05))
    ground = np.c_[x.ravel(), y.ravel(), np.tan(np.radians(8)) * x.ravel()]
    rock = np.array([[3.0, 0.0, np.tan(np.radians(8)) * 3.0 + h] for h in np.arange(0.05, 0.5, 0.05)])
    h = height_above_local_ground(np.vstack([ground, rock]), 0.2)
    assert (h[:len(ground)] < 0.05).all()          # well under voxel_layer's 0.10 m floor
    assert h[len(ground):].max() > 0.4             # the rock still towers


def test_ground_relative_cloud_stays_in_the_camera_frame():
    """The published frame must be the camera's (ray-trace origin inside the voxel grid), not base_footprint."""
    import rclpy
    from sensor_msgs.msg import Image
    from husky_isaac_bridge.depth_to_points import DepthToPoints
    rclpy.init()
    try:
        n = DepthToPoints()
        n.K = K
        n.T = (np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float), np.array([-0.27, 0.0, 0.857]))  # optical -> bf
        got = []
        n.pub.publish = got.append
        d = np.full((800, 1280), 3.0, np.float32)
        n.on_depth(Image(height=800, width=1280, step=1280 * 4, encoding="32FC1", data=d.tobytes(),
                         header=Header(frame_id="oak_rgb_camera_optical_frame")))
        assert got and got[0].header.frame_id == "oak_rgb_camera_optical_frame"
        n.destroy_node()
    finally:
        rclpy.shutdown()
