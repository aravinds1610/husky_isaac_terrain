"""base_controller -- stands in for the real Husky's ros2_control diff_drive_controller in Isaac Sim.

Same topics and behaviour as husky_control/config/control.yaml (husky_nav_ws), so twist_mux, the EKF
(localization.yaml) and Nav2 run unchanged:
In:   /husky_velocity_controller/cmd_vel_unstamped  geometry_msgs/Twist (twist_mux output on the real robot)
      /joint_states                                 sensor_msgs/JointState from Isaac (wheel positions)
Out:  /joint_command                                sensor_msgs/JointState wheel velocity targets (rad/s)
      /husky_velocity_controller/odom               nav_msgs/Odometry, odom -> base_link, no TF
                                                    (enable_odom_tf false: the EKF owns odom -> base_link)
Kinematics:  left/right wheel speed = (v -/+ w * wheel_separation / 2) / wheel_radius, both wheels of a side
             get the same command (wheels_per_side 1). wheel_separation 0.512 as the real config (the A300's
             track is 0.562; the real robot runs 0.512, so the sim does too).
Limits:      velocity and acceleration limits on v and w, preserve_turning_radius; cmd_vel_timeout -> zero.
Odometry:    pose integrated from wheel POSITION deltas (open_loop false), twist from the wheel velocities.
Yaw feedback (sim only, yaw_rate_feedback true): a PI loop on the platform IMU's gyro (/imu/data) adds wheel
             differential until the body turns at the commanded rate. The sim skid-steer has a dead zone while
             driving (0.3 rad/s commanded at 0.3-0.5 m/s turned 0.04) that no fixed multiplier can fix.
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState

LEFT = ("front_left_wheel_joint", "rear_left_wheel_joint")
RIGHT = ("front_right_wheel_joint", "rear_right_wheel_joint")


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def limit_axis(target, last, dt, v_max, a_max):
    """Velocity limit, then acceleration limit relative to the last output."""
    x = clamp(target, -v_max, v_max)
    if dt > 0:
        x = clamp(x, last - a_max * dt, last + a_max * dt)
    return x


def limit_twist(v, w, last_v, last_w, dt, lim, preserve_turning_radius=True):
    """lim: dict v_max, a_max, w_max, aw_max. With preserve_turning_radius, both axes are scaled by the
    stronger of the two reductions so v/w (the turning radius) is kept, as diff_drive_controller does."""
    lv = limit_axis(v, last_v, dt, lim["v_max"], lim["a_max"])
    lw = limit_axis(w, last_w, dt, lim["w_max"], lim["aw_max"])
    if preserve_turning_radius and abs(v) > 1e-9 and abs(w) > 1e-9:
        f = min(lv / v, lw / w)
        if 0 <= f < 1:
            lv, lw = v * f, w * f
    return lv, lw


def yaw_feedback(w_cmd, w_meas, integ, dt, kp, ki, i_max):
    """PI on yaw rate. Returns (yaw rate to send to the wheels, new integral). The integral is clamped to
    +-i_max (anti-windup where the body cannot turn faster) and cleared when no turn is commanded."""
    if abs(w_cmd) < 1e-3:
        return w_cmd, 0.0
    err = w_cmd - w_meas
    integ = clamp(integ + err * dt, -i_max, i_max)
    return w_cmd + kp * err + ki * integ, integ


def wheel_speeds(v, w, sep, radius):
    """Twist -> (left, right) wheel angular speed, rad/s."""
    return (v - w * sep / 2) / radius, (v + w * sep / 2) / radius


def wrap_delta(d):
    """Wheel position change mapped to (-pi, pi]: Isaac reports continuous wheel angles wrapped to +-pi
    (unwrapped, every turn of the wheel lost 2*pi*r = 1.04 m of odometry, 2026-12-14)."""
    return math.atan2(math.sin(d), math.cos(d))


def odom_step(x, y, th, d_left, d_right, sep, radius):
    """Integrate wheel rotation deltas (rad) into the planar pose (midpoint/Runge-Kutta 2, as diff_drive)."""
    ds = radius * (d_left + d_right) / 2
    dth = radius * (d_right - d_left) / sep
    mid = th + dth / 2
    return x + ds * math.cos(mid), y + ds * math.sin(mid), th + dth


class BaseController(Node):
    def __init__(self):
        super().__init__("base_controller")
        p = {"wheel_separation": 0.512, "wheel_separation_multiplier": 1.0, "wheel_radius": 0.1651, "publish_rate": 50.0, "cmd_vel_timeout": 0.5,
             "linear_max_velocity": 1.0, "linear_max_acceleration": 1.0,
             "angular_max_velocity": 1.0, "angular_max_acceleration": 1.0,
             "preserve_turning_radius": True, "odom_frame_id": "odom", "base_frame_id": "base_link",
             "yaw_rate_feedback": False, "yaw_kp": 1.0, "yaw_ki": 3.0, "yaw_i_max": 1.0,
             "pose_covariance_diagonal": [0.001, 0.001, 0.001, 0.001, 0.001, 0.01],
             "twist_covariance_diagonal": [0.001, 0.001, 0.001, 0.001, 0.001, 0.01]}
        self.p = {k: self.declare_parameter(k, v).value for k, v in p.items()}
        # as diff_drive_controller: the multiplier scales the separation for commands AND odometry, so a
        # skid-steer that slips sideways when turning still turns (and reports) the commanded rate
        self.sep = self.p["wheel_separation"] * self.p["wheel_separation_multiplier"]
        self.lim = {"v_max": self.p["linear_max_velocity"], "a_max": self.p["linear_max_acceleration"],
                    "w_max": self.p["angular_max_velocity"], "aw_max": self.p["angular_max_acceleration"]}
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.cmd, self.cmd_t = (0.0, 0.0), None
        self.out, self.out_t = (0.0, 0.0), None
        self.x = self.y = self.th = 0.0
        self.last_pos, self.twist = None, (0.0, 0.0)
        self.last_wheels, self.wheel_acc = None, [0.0] * 4  # unwrapped wheel angles
        self.create_subscription(Twist, "husky_velocity_controller/cmd_vel_unstamped", self.on_cmd, rel)
        self.create_subscription(JointState, "joint_states", self.on_joints, rel)
        self.gyro_z, self.gyro_t, self.yaw_i = 0.0, None, 0.0
        if self.p["yaw_rate_feedback"]:
            self.create_subscription(Imu, "imu/data", self.on_imu, rel)
        self.pub_cmd = self.create_publisher(JointState, "joint_command", rel)
        self.pub_odom = self.create_publisher(Odometry, "husky_velocity_controller/odom", rel)
        self.create_timer(1.0 / self.p["publish_rate"], self.on_timer)
        self.get_logger().info(f"wheel_separation {self.p['wheel_separation']} m x {self.p['wheel_separation_multiplier']}, "
                               f"wheel_radius {self.p['wheel_radius']} m")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_imu(self, m):
        self.gyro_z, self.gyro_t = m.angular_velocity.z, self.now()

    def on_cmd(self, m):
        self.cmd, self.cmd_t = (m.linear.x, m.angular.z), self.now()

    def on_joints(self, m):
        try:
            pos = [m.position[m.name.index(j)] for j in LEFT + RIGHT]
            vel = [m.velocity[m.name.index(j)] for j in LEFT + RIGHT] if m.velocity else [0.0] * 4
        except ValueError:
            return  # not the wheel joints
        # per-wheel deltas are unwrapped before averaging (the mean of two wrapped angles is not an angle)
        if self.last_wheels is not None:
            d = [wrap_delta(p - q) for p, q in zip(pos, self.last_wheels)]
            self.wheel_acc = [a + b for a, b in zip(self.wheel_acc, d)]
        self.last_wheels = pos
        left, right = (self.wheel_acc[0] + self.wheel_acc[1]) / 2, (self.wheel_acc[2] + self.wheel_acc[3]) / 2
        sep, r = self.sep, self.p["wheel_radius"]
        if self.last_pos is not None:
            self.x, self.y, self.th = odom_step(self.x, self.y, self.th, left - self.last_pos[0],
                                                right - self.last_pos[1], sep, r)
        self.last_pos = (left, right)
        wl, wr = (vel[0] + vel[1]) / 2, (vel[2] + vel[3]) / 2
        self.twist = (r * (wl + wr) / 2, r * (wr - wl) / sep)

    def on_timer(self):
        t = self.now()
        v, w = self.cmd
        if self.cmd_t is None or t - self.cmd_t > self.p["cmd_vel_timeout"]:
            v, w = 0.0, 0.0
        dt = 0.0 if self.out_t is None else max(0.0, t - self.out_t)
        self.out = limit_twist(v, w, *self.out, dt, self.lim, self.p["preserve_turning_radius"])
        self.out_t = t
        v_out, w_out = self.out
        if self.p["yaw_rate_feedback"] and self.gyro_t is not None and t - self.gyro_t < 0.2:
            w_out, self.yaw_i = yaw_feedback(w_out, self.gyro_z, self.yaw_i, dt, self.p["yaw_kp"],
                                             self.p["yaw_ki"], self.p["yaw_i_max"])
        wl, wr = wheel_speeds(v_out, w_out, self.sep, self.p["wheel_radius"])
        cmd = JointState(name=list(LEFT + RIGHT), velocity=[wl, wl, wr, wr])
        cmd.header.stamp = self.get_clock().now().to_msg()
        self.pub_cmd.publish(cmd)

        o = Odometry()
        o.header.stamp = cmd.header.stamp
        o.header.frame_id, o.child_frame_id = self.p["odom_frame_id"], self.p["base_frame_id"]
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(self.th / 2), math.cos(self.th / 2)
        o.twist.twist.linear.x, o.twist.twist.angular.z = self.twist
        for i, c in enumerate(self.p["pose_covariance_diagonal"]):
            o.pose.covariance[7 * i] = c
        for i, c in enumerate(self.p["twist_covariance_diagonal"]):
            o.twist.covariance[7 * i] = c
        self.pub_odom.publish(o)


def main():
    rclpy.init()
    node = BaseController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C / launch shutdown: exit 0, no traceback
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
