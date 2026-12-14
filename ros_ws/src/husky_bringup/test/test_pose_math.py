"""Unit tests for the FAST-LIO body -> base_link re-expression (lio_base_odom)."""

import math

from husky_bringup.pose_math import body_to_base, compose, inverse, rotate_covariance


def yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def close(a, b, tol=1e-9):
    return all(abs(x - y) < tol for x, y in zip(a, b))


# Worst case: an IMU ~0.28 m behind base_link and turned 180 deg (the teammate's
# original arch model, before sensor_arch_forward_link). Covers yaw-0 mounts too.
MOUNT = ((-0.280, -0.023, 0.741), yaw_quat(math.pi))


def base_motion_to_lio(t_odom_base):
    """Return what FAST-LIO would report for a given base_link motion (forward model)."""
    return compose(compose(inverse(MOUNT), t_odom_base), MOUNT)


def test_inverse_roundtrip():
    t = ((1.0, -2.0, 0.5), yaw_quat(0.7))
    ident = compose(t, inverse(t))
    assert close(ident[0], (0, 0, 0)) and abs(yaw_of(ident[1])) < 1e-9


def test_start_pose_is_identity():
    t, q = body_to_base(MOUNT, ((0, 0, 0), (0, 0, 0, 1)))
    assert close(t, (0, 0, 0)) and abs(yaw_of(q)) < 1e-9


def test_forward_drive_reads_forward():
    # Base drives 1 m forward. The 180-deg LiDAR sees itself move -1 m in x.
    lio = base_motion_to_lio(((1.0, 0.0, 0.0), yaw_quat(0.0)))
    assert lio[0][0] < -0.99           # the raw /Odometry the EKF used to fuse
    t, q = body_to_base(MOUNT, lio)
    assert close(t, (1.0, 0.0, 0.0)) and abs(yaw_of(q)) < 1e-9


def test_turn_in_place_has_no_translation():
    # Base spins 90 deg on the spot. The off-centre LiDAR sweeps an arc.
    lio = base_motion_to_lio(((0.0, 0.0, 0.0), yaw_quat(math.pi / 2)))
    assert math.hypot(lio[0][0], lio[0][1]) > 0.3
    t, q = body_to_base(MOUNT, lio)
    assert close(t, (0.0, 0.0, 0.0)) and abs(yaw_of(q) - math.pi / 2) < 1e-9


def test_arbitrary_motion_roundtrips():
    motion = ((2.5, -1.2, 0.0), yaw_quat(-2.1))
    t, q = body_to_base(MOUNT, base_motion_to_lio(motion))
    assert close(t, motion[0]) and abs(yaw_of(q) - (-2.1)) < 1e-9


def test_covariance_rotation_180_swaps_nothing_but_signs():
    cov = [0.0] * 36
    cov[0], cov[1], cov[6], cov[7], cov[35] = 0.04, 0.01, 0.01, 0.09, 0.02
    out = rotate_covariance(cov, yaw_quat(math.pi))
    assert close(out, cov, 1e-12)      # xx, xy, yy, yaw-yaw invariant under 180 deg


def test_covariance_rotation_90_swaps_x_and_y():
    cov = [0.0] * 36
    cov[0], cov[7] = 0.04, 0.09
    out = rotate_covariance(cov, yaw_quat(math.pi / 2))
    assert abs(out[0] - 0.09) < 1e-12 and abs(out[7] - 0.04) < 1e-12
