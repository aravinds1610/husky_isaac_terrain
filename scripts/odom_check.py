"""Phase 4a step 2 check: base_controller drives the sim from cmd_vel and its wheel odometry tracks the truth.

Run (sim with --gt-csv CSV and base_controller running, ROS 2 + ros_ws sourced):
    python3 scripts/odom_check.py --gt-csv CSV
Segments (sim time): 0.5 m/s straight 8 s, stop, spin 0.5 rad/s 6 s, then cmd_vel goes SILENT (timeout test).
Pass/fail: odom rate, acceleration ramp, straight distance odom vs truth, stop after the cmd_vel timeout.
The spin's odom vs true yaw is reported, not judged: on a skid-steer, wheel odometry over-reports rotation
(the wheels slip sideways), which is why the real robot's EKF fuses the IMU.
"""
import argparse
import math
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock

ap = argparse.ArgumentParser()
ap.add_argument("--gt-csv", required=True)
args = ap.parse_args()


class Check(Node):
    def __init__(self):
        super().__init__("odom_check")
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.now, self.odom = None, []
        self.create_subscription(Clock, "/clock", lambda m: setattr(self, "now", m.clock.sec + m.clock.nanosec * 1e-9), rel)
        self.create_subscription(Odometry, "/husky_velocity_controller/odom", self.on_odom, rel)
        self.pub = self.create_publisher(Twist, "/husky_velocity_controller/cmd_vel_unstamped", rel)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        self.odom.append((self.now, m.pose.pose.position.x, m.pose.pose.position.y,
                          2 * math.atan2(q.z, q.w), m.twist.twist.linear.x))

    def run(self, secs, v=None, w=0.0):
        """Spin for secs of sim time, publishing (v, w) at ~20 Hz wall unless v is None (silent)."""
        while self.now is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        t_end, w0 = self.now + secs, time.time()
        while self.now < t_end:
            if v is not None:
                t = Twist()
                t.linear.x, t.angular.z = v, w
                self.pub.publish(t)
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() - w0 > 120 + 10 * secs:
                raise RuntimeError("sim clock stalled")
        return self.now


results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


rclpy.init()
n = Check()
n.run(4.0)                        # settle, odom arriving
t0 = n.run(2.0, 0.0)
t1 = n.run(8.0, 0.5)              # straight
t2 = n.run(3.0, 0.0)              # stop
t3 = n.run(6.0, 0.0, 0.5)         # spin in place
t4 = n.run(4.0)                   # SILENT: base_controller must time out and stop the robot
n.destroy_node()
rclpy.shutdown()

od = np.array([o for o in n.odom if o[0] is not None])
gt = np.loadtxt(args.gt_csv, delimiter=",", skiprows=1)
gt = gt[gt[:, 0] > 0]


def at(arr, t, cols):
    return arr[np.argmin(np.abs(arr[:, 0] - t)), cols]


def gt_yaw(t):
    qw, qx, qy, qz = at(gt, t, slice(4, 8))
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


seg = od[(od[:, 0] >= t0) & (od[:, 0] <= t1)]
rate = (len(seg) - 1) / (seg[-1, 0] - seg[0, 0])
check("odom rate", 45 <= rate <= 55, f"{rate:.1f} Hz sim (publish_rate 50)")

# acceleration limit 1.0 m/s^2: 0 -> 0.5 m/s takes ~0.5 s; reached ~90% by 0.6 s, not before 0.35 s
v_odom = od[(od[:, 0] >= t0) & (od[:, 0] <= t1), :]  # run() returns the END of a segment: t0 = drive start
t_90 = v_odom[np.argmax(v_odom[:, 4] >= 0.45), 0] - t0
check("acceleration ramp (limit 1 m/s^2)", 0.35 <= t_90 <= 0.9, f"0 -> 0.45 m/s in {t_90:.2f} s sim")

d_odom = np.linalg.norm(at(od, t2, slice(1, 3)) - at(od, t0, slice(1, 3)))
d_true = np.linalg.norm(at(gt, t2, slice(1, 3)) - at(gt, t0, slice(1, 3)))
err = abs(d_odom - d_true) / d_true
check("straight: odom vs true distance", err < 0.05, f"odom {d_odom:.3f} m, true {d_true:.3f} m ({100 * err:.1f}%)")
v_mean = np.mean(v_odom[v_odom[:, 0] >= t0 + 1.0, 4])
check("straight: speed", abs(v_mean - 0.5) < 0.025, f"{v_mean:.3f} m/s odom twist (commanded 0.5)")

yo = wrap(at(od, t4, 3) - at(od, t3 - 6.0, 3))
yt = wrap(gt_yaw(t4) - gt_yaw(t3 - 6.0))
print(f"[info] spin 0.5 rad/s x 6 s (3.0 rad commanded): odom yaw {yo:.3f} rad, true {yt:.3f} rad, "
      f"true/odom {yt / yo if yo else float('nan'):.2f}")

moved = np.linalg.norm(at(gt, t4, slice(1, 3)) - at(gt, t4 - 2.0, slice(1, 3)))
dyaw = abs(wrap(gt_yaw(t4) - gt_yaw(t4 - 2.0)))
check("stops after cmd_vel timeout", moved < 0.01 and dyaw < 0.01,
      f"last 2 s of silence: {moved:.3f} m, {dyaw:.3f} rad")
sys.exit(0 if all(results) else 1)
