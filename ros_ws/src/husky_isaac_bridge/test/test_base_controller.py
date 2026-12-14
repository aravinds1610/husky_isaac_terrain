"""Unit tests for base_controller's kinematics, limits and odometry (no ROS graph needed)."""
import math

from husky_isaac_bridge.base_controller import limit_twist, odom_step, wheel_speeds

SEP, R = 0.512, 0.1651
LIM = {"v_max": 1.0, "a_max": 1.0, "w_max": 1.0, "aw_max": 1.0}


def test_straight_wheel_speeds():
    l, r = wheel_speeds(0.33, 0.0, SEP, R)
    assert math.isclose(l, 0.33 / R) and math.isclose(r, 0.33 / R)


def test_spin_wheel_speeds():
    l, r = wheel_speeds(0.0, 1.0, SEP, R)
    assert math.isclose(r, SEP / 2 / R) and math.isclose(l, -SEP / 2 / R)


def test_velocity_limit():
    v, w = limit_twist(5.0, 0.0, 1.0, 0.0, 0.0, LIM)
    assert math.isclose(v, 1.0) and w == 0.0


def test_acceleration_limit():
    v, _ = limit_twist(1.0, 0.0, 0.0, 0.0, 0.1, LIM)  # 1 m/s^2 for 0.1 s
    assert math.isclose(v, 0.1)


def test_preserves_turning_radius():
    v, w = limit_twist(0.5, 1.0, 0.0, 0.0, 0.1, LIM)  # w limited to 0.1 -> v scaled to 0.05
    assert math.isclose(w, 0.1) and math.isclose(v, 0.05) and math.isclose(v / w, 0.5)


def test_odom_inverts_wheel_speeds():
    """Command a twist, integrate the resulting wheel rotation for 1 s: odom must give back that motion."""
    v, w, dt = 0.4, 0.3, 0.01
    l, r = wheel_speeds(v, w, SEP, R)
    x = y = th = 0.0
    for _ in range(100):
        x, y, th = odom_step(x, y, th, l * dt, r * dt, SEP, R)
    assert math.isclose(th, w * 1.0, rel_tol=1e-9)
    rad = v / w  # arc of radius v/w
    assert math.isclose(x, rad * math.sin(th), rel_tol=1e-4)
    assert math.isclose(y, rad * (1 - math.cos(th)), rel_tol=1e-4)


def test_odom_through_wrapped_wheel_angles():
    """Isaac reports wheel angles wrapped to +-pi: 4 m straight (24 rad of wheel turn) must still give 4 m."""
    import rclpy
    from sensor_msgs.msg import JointState
    from husky_isaac_bridge.base_controller import BaseController, LEFT, RIGHT
    rclpy.init()
    try:
        bc = BaseController()
        ang = 0.0
        for _ in range(500):
            ang += (4.0 / R) / 500
            a = math.atan2(math.sin(ang), math.cos(ang))
            bc.on_joints(JointState(name=list(LEFT + RIGHT), position=[a] * 4, velocity=[0.0] * 4))
        assert abs(bc.x - (4.0 - 4.0 / 500)) < 1e-6 and abs(bc.y) < 1e-9
        bc.destroy_node()
    finally:
        rclpy.shutdown()
