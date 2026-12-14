"""Record the LiDAR/IMU/FAST-LIO topics from a running sim and report rates and odometry drift.

Run (sim, isaac_to_livox and fastlio_mapping already running, ROS 2 + ros_ws sourced):
    python3 scripts/lio_check.py --seconds 60
Prints per-topic rates in SIM time, the FAST-LIO pose over time, and its final drift.
At rest the robot does not move, so every metre FAST-LIO reports after the settling window is error.
"""
import argparse
import math
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from nav_msgs.msg import Odometry
from livox_ros_driver2.msg import CustomMsg


SETTLE = 2.0  # s
DRIFT_PCT = 1.0  # end-point error / distance driven. My chosen limit (assumed typical LIO drift outdoors, not measured)


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class Rec(Node):
    def __init__(self):
        super().__init__("lio_check", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", value=True)])
        q = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.t = {k: [] for k in ("raw", "livox", "imu", "odom")}
        self.wall = {k: [] for k in self.t}
        self.npts, self.odom, self.quat = [], [], []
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
        self.quat.append((o.w, o.x, o.y, o.z))


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def compare_gt(n, path):
    """FAST-LIO reports livox_imu_link relative to its own start pose; express the ground truth the
    same way (relative to the true IMU pose at FAST-LIO's first output) and compare at its stamps."""
    g = np.genfromtxt(path, delimiter=",", names=True)
    t = np.array([o[0] for o in n.odom])
    keep = (t >= g["t"][0]) & (t <= g["t"][-1])
    t, lio = t[keep], np.array([o[1:4] for o in n.odom])[keep]
    lio_yaw = np.array([yaw_of(quat_to_R(*q)) for q in np.array(n.quat)[keep]])
    gp = np.c_[[np.interp(t, g["t"], g[k]) for k in "xyz"]].T
    k0 = np.searchsorted(g["t"], t[0])
    R0 = quat_to_R(g["qw"][k0], g["qx"][k0], g["qy"][k0], g["qz"][k0])
    gt = (gp - gp[0]) @ R0  # rows: R0^T (p - p0)
    gyaw = np.array([yaw_of(R0.T @ quat_to_R(g["qw"][k], g["qx"][k], g["qy"][k], g["qz"][k]))
                     for k in np.searchsorted(g["t"], t).clip(0, len(g) - 1)])
    err = np.linalg.norm(lio - gt, axis=1)
    err_xy = np.linalg.norm(lio[:, :2] - gt[:, :2], axis=1)
    dyaw = np.degrees(np.angle(np.exp(1j * (lio_yaw - gyaw))))
    dist = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
    for i in np.linspace(0, len(t) - 1, 9).astype(int):
        print(f"  t+{t[i] - t[0]:6.1f}s  true ({gt[i, 0]:+7.2f}, {gt[i, 1]:+7.2f}, {gt[i, 2]:+5.2f})  "
              f"fast-lio ({lio[i, 0]:+7.2f}, {lio[i, 1]:+7.2f}, {lio[i, 2]:+5.2f})  err {err[i] * 100:5.1f} cm  "
              f"yaw err {dyaw[i]:+5.2f} deg")
    pct = 100 * err[-1] / max(dist, 1e-6)
    print(f"[info] driven {dist:.1f} m; error max {err.max() * 100:.1f} cm (xy {err_xy.max() * 100:.1f}, "
          f"z {np.abs(lio[:, 2] - gt[:, 2]).max() * 100:.1f}), final {err[-1] * 100:.1f} cm; "
          f"yaw error max {np.abs(dyaw).max():.2f} deg")
    good = dist > 5 and pct < DRIFT_PCT
    print(f"[{'PASS' if good else 'FAIL'}] end-point drift {pct:.2f}% of distance (limit {DRIFT_PCT}%)")
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0, help="wall seconds to record")
    ap.add_argument("--gt-csv", default="", help="compare with run_sim.py --drive ground truth")
    ap.add_argument("--first", type=int, default=0, help="also print the first N poses one by one")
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
        for t, x, y, z, yaw in n.odom[:a.first]:
            print(f"  first: t+{t - t0:5.2f}s  xyz ({x:+.4f}, {y:+.4f}, {z:+.4f}) m  yaw {yaw:+.3f} deg")
        for i in range(0, len(n.odom), max(1, len(n.odom) // 8)):
            t, x, y, z, yaw = n.odom[i]
            print(f"  t+{t - t0:5.1f}s  xyz ({x:+.3f}, {y:+.3f}, {z:+.3f}) m  yaw {yaw:+.2f} deg")
        # FAST-LIO settles for ~0.5 s after start (2026-12-14: ~8 cm swing, then holds); drift is
        # measured from the pose at SETTLE s, and the startup swing is reported separately.
        t_move = math.inf  # with ground truth, "at rest" ends when the robot first moves 2 cm
        if a.gt_csv:
            g = np.genfromtxt(a.gt_csv, delimiter=",", names=True)
            moved = np.hypot(g["x"] - g["x"][0], g["y"] - g["y"][0]) > 0.02
            t_move = g["t"][np.argmax(moved)] if moved.any() else math.inf
        settled = [o for o in n.odom if SETTLE <= o[0] - t0 and o[0] < t_move]
        if not settled:
            print(f"[FAIL] no poses after the {SETTLE} s settling window")
            ok = False
        else:
            s0, s1 = np.array(settled[0][1:4]), np.array(settled[-1][1:4])
            swing = max(math.dist(o[1:4], n.odom[0][1:4]) for o in n.odom if o[0] - t0 < SETTLE)
            drift = float(np.linalg.norm(s1 - s0))
            dyaw = settled[-1][4] - settled[0][4]
            print(f"[info] startup swing in the first {SETTLE} s: {swing * 100:.1f} cm (not counted)")
            print(f"[{'PASS' if drift < 0.05 else 'FAIL'}] at-rest drift from t+{SETTLE} s to "
                  f"t+{settled[-1][0] - t0:.0f} s sim: {drift * 100:.1f} cm, yaw {dyaw:+.2f} deg (limit 5 cm)")
        ok &= drift < 0.05
    if a.gt_csv and len(n.odom) >= 2:
        ok &= compare_gt(n, a.gt_csv)
    print("RESULT:", "PASS" if ok else "FAIL")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
