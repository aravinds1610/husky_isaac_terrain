"""Phase 4a step 1 check: Isaac takes wheel commands from ROS and publishes joint states + platform IMU.

Run (sim running with --gt-csv CSV, ROS 2 sourced):
    python3 scripts/base_check.py --gt-csv CSV
1. At rest: /joint_states and /imu/data rates (sim time), wheel joint names, IMU frame and gravity.
2. /joint_command: every wheel at --wheel rad/s for --secs sim seconds, then zero.
3. Ground truth (the CSV run_sim.py writes): mean speed over the steady part vs wheel * radius,
   and that the robot stops after the zero command. Exit 0 = all pass.
"""
import argparse
import math
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState

WHEELS = ["front_left_wheel_joint", "front_right_wheel_joint", "rear_left_wheel_joint", "rear_right_wheel_joint"]
WHEEL_R = 0.1651  # m, robot/a300.urdf

ap = argparse.ArgumentParser()
ap.add_argument("--gt-csv", required=True)
ap.add_argument("--wheel", type=float, default=2.0, help="rad/s on every wheel")
ap.add_argument("--secs", type=float, default=10.0, help="sim seconds of driving")
ap.add_argument("--rest", type=float, default=5.0, help="sim seconds of measuring at rest")
args = ap.parse_args()


class Check(Node):
    def __init__(self):
        super().__init__("base_check")
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.now = None
        self.js, self.imu = [], []
        self.create_subscription(Clock, "/clock", self.on_clock, rel)
        self.create_subscription(JointState, "/joint_states", lambda m: self.js.append((self.now, m)), rel)
        self.create_subscription(Imu, "/imu/data", lambda m: self.imu.append((self.now, m)), rel)
        self.pub = self.create_publisher(JointState, "/joint_command", rel)

    def on_clock(self, m):
        self.now = m.clock.sec + m.clock.nanosec * 1e-9

    def spin_until(self, t_sim, cmd=None, wall_max=600):
        w0 = time.time()
        while (self.now is None or self.now < t_sim) and time.time() - w0 < wall_max:
            if cmd is not None and self.now is not None:
                self.pub.publish(JointState(name=WHEELS, velocity=[cmd] * 4))
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.now is None or self.now < t_sim:
            raise RuntimeError(f"sim clock did not reach {t_sim:.1f} s (now {self.now})")


def rate(samples, t0, t1):
    ts = [t for t, _ in samples if t is not None and t0 <= t <= t1]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0


results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


rclpy.init()
n = Check()
n.spin_until(-1)  # first /clock
n.spin_until(n.now + 3.0)  # settle
t_rest0 = n.now
n.spin_until(t_rest0 + args.rest)
t_rest1 = n.now

# 1. at rest
r_js, r_imu = rate(n.js, t_rest0, t_rest1), rate(n.imu, t_rest0, t_rest1)
check("/joint_states rate", r_js >= 30, f"{r_js:.1f} Hz sim (one per rendered frame expected, 60)")
check("/imu/data rate", r_imu >= 100, f"{r_imu:.1f} Hz sim (one per physics step expected, 240)")
names = list(n.js[-1][1].name) if n.js else []
check("wheel joints in /joint_states", all(w in names for w in WHEELS), names)
if n.imu:
    m = n.imu[-1][1]
    a = m.linear_acceleration
    check("IMU frame", m.header.frame_id == "imu_link", m.header.frame_id)
    check("IMU gravity at rest", abs(a.z - 9.81) < 0.3 and math.hypot(a.x, a.y) < 0.3,
          f"acc ({a.x:.3f}, {a.y:.3f}, {a.z:.3f}) m/s^2")
else:
    check("IMU messages", False, "none received")

# 2. drive, then stop
t_go = n.now
n.spin_until(t_go + args.secs, cmd=args.wheel)
t_stop = n.now
n.spin_until(t_stop + 3.0, cmd=0.0)
t_end = n.now
vel = [np.mean(np.abs([m.velocity[m.name.index(w)] for w in WHEELS])) for t, m in n.js
       if t is not None and t_go + 2 <= t <= t_stop]
n.destroy_node()
rclpy.shutdown()

# 3. ground truth
gt = np.loadtxt(args.gt_csv, delimiter=",", skiprows=1)
gt = gt[gt[:, 0] > 0]


def xy_at(t):
    return gt[np.argmin(np.abs(gt[:, 0] - t)), 1:3]


a, b = t_go + 2.0, t_stop  # skip the spin-up
v = np.linalg.norm(xy_at(b) - xy_at(a)) / (b - a)
v_exp = args.wheel * WHEEL_R
check("joint_states wheel speed while driving", len(vel) > 0 and abs(np.mean(vel) - args.wheel) < 0.1 * args.wheel,
      f"{np.mean(vel) if vel else float('nan'):.3f} rad/s (commanded {args.wheel})")
check("true speed vs wheel * radius", abs(v - v_exp) < 0.15 * v_exp, f"{v:.3f} m/s (expected {v_exp:.3f})")
drift = np.linalg.norm(xy_at(t_end) - xy_at(t_stop + 1.5))
check("stops after zero command", drift < 0.02, f"{drift:.3f} m moved in the last 1.5 s")
moved = np.linalg.norm(xy_at(t_stop) - xy_at(t_go))
print(f"[info] {moved:.2f} m driven between {t_go:.1f} and {t_stop:.1f} s sim")
sys.exit(0 if all(results) else 1)
