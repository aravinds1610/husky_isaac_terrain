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
