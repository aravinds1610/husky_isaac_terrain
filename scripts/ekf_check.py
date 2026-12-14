"""Phase 4a step 3 check: the full odometry chain (base.launch.py) against Isaac ground truth.

Run (sim with --gt-csv CSV + `ros2 launch husky_isaac_bridge base.launch.py`, ROS 2 + ros_ws sourced):
    python3 scripts/ekf_check.py --gt-csv CSV [--side 2.0]
Drives a square through twist_mux (/cmd_vel, the navigation input), steering closed-loop on the EKF's
/odometry/filtered as Nav2 would. Then: TF tree complete, EKF + FAST-LIO rates, and EKF / FAST-LIO /
wheel odometry against the true base_link pose (start-relative) at each corner. Exit 0 = all pass.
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
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from tf2_ros import Buffer, TransformListener

T_BASE_IMU = np.array([-0.2578, 0.0233])  # livox_imu_link in base_link (x, y), robot/a300.urdf.xacro
FRAMES = [("odom", "base_link"), ("base_link", "front_left_wheel_link"), ("base_link", "livox_imu_link"),
          ("base_link", "imu_link"), ("base_link", "oak_rgb_camera_optical_frame"), ("odom", "camera_init")]

ap = argparse.ArgumentParser()
ap.add_argument("--gt-csv", required=True)
ap.add_argument("--side", type=float, default=2.0)
args = ap.parse_args()


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Check(Node):
    def __init__(self):
        super().__init__("ekf_check", parameter_overrides=[rclpy.parameter.Parameter(
            "use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.now = None
        self.last = {}
        self.log = {"ekf": [], "lio": [], "wheel": []}
        self.create_subscription(Clock, "/clock", self.on_clock, rel)
        for key, topic in (("ekf", "/odometry/filtered"), ("lio", "/odometry/lio"),
                           ("wheel", "/husky_velocity_controller/odom")):
            self.create_subscription(Odometry, topic, lambda m, k=key: self.on_odom(k, m), qos_profile_sensor_data)
        self.pub = self.create_publisher(Twist, "/cmd_vel", rel)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)

    def on_clock(self, m):
        self.now = m.clock.sec + m.clock.nanosec * 1e-9

    def on_odom(self, k, m):
        p = m.pose.pose.position
        self.last[k] = (p.x, p.y, yaw_of(m.pose.pose.orientation))
        self.log[k].append((self.now, *self.last[k]))

    def spin(self, secs=0.05):
        rclpy.spin_once(self, timeout_sec=secs)

    def wait_sim(self, s):
        while self.now is None:
            self.spin()
        t = self.now + s
        while self.now < t:
            self.spin()

    def cmd(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = v, w
        self.pub.publish(t)


results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


rclpy.init()
n = Check()
w0 = time.time()
while ("ekf" not in n.last or "lio" not in n.last) and time.time() - w0 < 180:
    n.spin()
n.wait_sim(5.0)  # FAST-LIO settles

missing = []
for a, b in FRAMES:
    try:
        n.tf.lookup_transform(a, b, Time())
    except Exception:
        missing.append(f"{a}->{b}")
check("TF tree", not missing, "missing: " + ", ".join(missing) if missing else f"{len(FRAMES)} transforms found")

t_r0 = n.now
n.wait_sim(3.0)
for k, lo in (("ekf", 25), ("lio", 8)):
    c = [t for t, *_ in n.log[k] if t is not None and t >= t_r0]
    r = (len(c) - 1) / (c[-1] - c[0]) if len(c) > 2 else 0
    check(f"/{'odometry/filtered' if k == 'ekf' else 'odometry/lio'} rate", r >= lo, f"{r:.1f} Hz sim")

corners = [(n.now, "start")]
for side in range(4):
    x0, y0, th0 = n.last["ekf"]
    while math.hypot(n.last["ekf"][0] - x0, n.last["ekf"][1] - y0) < args.side:  # straight, hold heading
        n.cmd(0.5, max(-0.5, min(0.5, 2.0 * wrap(th0 - n.last["ekf"][2]))))
        n.spin(0.02)
    target = wrap(th0 + math.pi / 2)
    t_turn = n.now
    while abs(wrap(target - n.last["ekf"][2])) > math.radians(1.0):  # turn left 90 deg on the EKF yaw
        e = wrap(target - n.last["ekf"][2])
        n.cmd(0.0, math.copysign(max(0.3, min(1.0, 2.0 * abs(e))), e))
        n.spin(0.02)
        if n.now - t_turn > 120:
            break
    n.cmd(0.0, 0.0)
    n.wait_sim(1.5)
    corners.append((n.now, f"corner {side + 1}"))
    print(f"[info] side {side + 1} done at {n.now:.1f} s sim (turn {n.now - t_turn - 1.5:.1f} s)", flush=True)
n.destroy_node()
rclpy.shutdown()

gt = np.loadtxt(args.gt_csv, delimiter=",", skiprows=1)
gt = gt[gt[:, 0] > 0]


def gt_base(t):
    r = gt[np.argmin(np.abs(gt[:, 0] - t))]
    qw, qx, qy, qz = r[4:8]
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    c, s = math.cos(yaw), math.sin(yaw)
    xy = r[1:3] - np.array([[c, -s], [s, c]]) @ T_BASE_IMU
    return xy, yaw


def est(k, t):
    a = np.array([e for e in n.log[k] if e[0] is not None])
    return a[np.argmin(np.abs(a[:, 0] - t)), 1:]


# odom starts at the robot's start pose: compare start-relative true poses
xy0, yaw0 = gt_base(corners[0][0])
R0 = np.array([[math.cos(yaw0), math.sin(yaw0)], [-math.sin(yaw0), math.cos(yaw0)]])
e0 = {k: est(k, corners[0][0]) for k in n.log}
worst = {k: (0.0, 0.0) for k in n.log}
print("[info] corner: true (x, y, yaw deg) | position error m / yaw error deg: ekf, lio, wheel", flush=True)
for t, lab in corners[1:]:
    xy, yaw = gt_base(t)
    txy, tyaw = R0 @ (xy - xy0), wrap(yaw - yaw0)
    errs = []
    for k in ("ekf", "lio", "wheel"):
        e = est(k, t)
        de = np.linalg.norm(e[:2] - e0[k][:2] - txy) if k == "wheel" else np.linalg.norm(e[:2] - txy)
        dy = abs(math.degrees(wrap(e[2] - (e0[k][2] if k == "wheel" else 0) - tyaw)))
        worst[k] = (max(worst[k][0], de), max(worst[k][1], dy))
        errs.append(f"{de:.3f}/{dy:.1f}")
    print(f"[info] {lab}: ({txy[0]:.2f}, {txy[1]:.2f}, {math.degrees(tyaw):.0f}) | " + "  ".join(errs), flush=True)
check("EKF position vs truth", worst["ekf"][0] < 0.25, f"worst {worst['ekf'][0]:.3f} m over a {4 * args.side:.0f} m square")
check("EKF yaw vs truth", worst["ekf"][1] < 3.0, f"worst {worst['ekf'][1]:.1f} deg")
check("FAST-LIO (at base_link) vs truth", worst["lio"][0] < 0.25, f"worst {worst['lio'][0]:.3f} m, {worst['lio'][1]:.1f} deg")
sys.exit(0 if all(results) else 1)
