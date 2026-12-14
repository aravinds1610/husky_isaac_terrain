"""
Rigid-transform helpers for lio_base_odom. Pure Python, so they unit-test without ROS.

A transform is a (t, q) pair: translation (x, y, z) and unit quaternion (x, y, z, w),
the same component order as geometry_msgs.
"""

import math


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_conj(q):
    return (-q[0], -q[1], -q[2], q[3])


def quat_normalize(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def rotate(q, v):
    """Rotate vector v by unit quaternion q."""
    x, y, z, w = quat_mul(quat_mul(q, (v[0], v[1], v[2], 0.0)), quat_conj(q))
    return (x, y, z)


def rot_matrix(q):
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def compose(a, b):
    """Return a * b (apply b, then a). Frames chain left to right, T_ab * T_bc = T_ac."""
    ta, qa = a
    tb, qb = b
    rb = rotate(qa, tb)
    return ((ta[0] + rb[0], ta[1] + rb[1], ta[2] + rb[2]), quat_normalize(quat_mul(qa, qb)))


def inverse(a):
    t, q = a
    qi = quat_conj(q)
    ti = rotate(qi, t)
    return ((-ti[0], -ti[1], -ti[2]), qi)


def body_to_base(t_base_body, t_camera_init_body):
    """
    Re-express FAST-LIO's pose at base_link.

    FAST-LIO reports T(camera_init -> body), where camera_init is the body pose at
    start-up. With odom -> camera_init pinned to the mount offset T(base -> body),
    the robot pose is

        T(odom -> base) = T(base -> body) * T(camera_init -> body) * T(base -> body)^-1

    i.e. base_link's motion, not the motion of a LiDAR that sits off-centre (and
    possibly turned). Without this, turning in place reads as translation, and a
    LiDAR mounted turned 180 deg reads driving forward as driving backwards.
    """
    return compose(compose(t_base_body, t_camera_init_body), inverse(t_base_body))


def rotate_covariance(cov, q):
    """Rotate a row-major 6x6 pose covariance by q, i.e. R6 * C * R6^T with R6 = diag(R, R)."""
    r = rot_matrix(q)
    r6 = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            r6[i][j] = r[i][j]
            r6[i + 3][j + 3] = r[i][j]
    c = [list(cov[i * 6:(i + 1) * 6]) for i in range(6)]
    rc = [[sum(r6[i][k] * c[k][j] for k in range(6)) for j in range(6)] for i in range(6)]
    out = [[sum(rc[i][k] * r6[j][k] for k in range(6)) for j in range(6)] for i in range(6)]
    return [v for row in out for v in row]
