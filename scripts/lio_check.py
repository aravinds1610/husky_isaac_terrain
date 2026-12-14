"""Record the LiDAR/IMU/FAST-LIO topics from a running sim and report rates and odometry drift.

Run (sim, isaac_to_livox and fastlio_mapping already running, ROS 2 + ros_ws sourced):
    python3 scripts/lio_check.py --seconds 60
Prints per-topic rates in SIM time, the FAST-LIO pose over time, and its final drift.
At rest the robot does not move, so every metre FAST-LIO reports is error.
"""
import argparse
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from nav_msgs.msg import Odometry
from livox_ros_driver2.msg import CustomMsg


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class Rec(Node):
    def __init__(self):
        super().__init__("lio_check", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", value=True)])
        q = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.t = {k: [] for k in ("raw", "livox", "imu", "odom")}
        self.wall = {k: [] for k in self.t}
        self.npts, self.odom = [], []
        self.create_subscription(PointCloud2, "/livox/points_raw", lambda m: self.add("raw", m.header), q)
        self.create_subscription(CustomMsg, "/livox/lidar", self.on_livox, q)
        self.create_subscription(Imu, "/livox/imu", lambda m: self.add("imu", m.header), q)
        self.create_subscription(Odometry, "/Odometry", self.on_odom, q)

    def add(self, k, h):
        self.t[k].append(stamp(h))
        self.wall[k].append(time.monotonic())

    def on_livox(self, m):
        self.add("livox", m.header)
        self.npts.append(m.point_num)

    def on_odom(self, m):
        self.add("odom", m.header)
        p, o = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.degrees(math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y ** 2 + o.z ** 2)))
        self.odom.append((stamp(m.header), p.x, p.y, p.z, yaw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0, help="wall seconds to record")
    a = ap.parse_args()
    rclpy.init()
    n = Rec()
    end = time.monotonic() + a.seconds
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    ok = True
    for k, ts in n.t.items():
        if len(ts) < 2:
            print(f"[FAIL] {k}: {len(ts)} messages")
            ok = False
            continue
        span = ts[-1] - ts[0]
        wall = n.wall[k][-1] - n.wall[k][0]
        print(f"[info] {k:5s}: {len(ts)} msgs, {(len(ts) - 1) / span:6.1f} Hz sim, "
              f"{(len(ts) - 1) / wall:6.1f} Hz wall, sim/wall {span / wall:.2f}")
    if n.npts:
        print(f"[info] points per /livox/lidar scan: mean {sum(n.npts) / len(n.npts):.0f}, min {min(n.npts)}")
    if len(n.odom) >= 2:
        t0 = n.odom[0][0]
        for i in range(0, len(n.odom), max(1, len(n.odom) // 8)):
            t, x, y, z, yaw = n.odom[i]
            print(f"  t+{t - t0:5.1f}s  xyz ({x:+.3f}, {y:+.3f}, {z:+.3f}) m  yaw {yaw:+.2f} deg")
        t, x, y, z, yaw = n.odom[-1]
        drift = math.sqrt(x * x + y * y + z * z)
        print(f"[{'PASS' if drift < 0.05 else 'FAIL'}] at-rest drift after {t - t0:.0f} s sim: "
              f"{drift:.3f} m, yaw {yaw:+.2f} deg (limit 0.05 m)")
        ok &= drift < 0.05
    print("RESULT:", "PASS" if ok else "FAIL")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
