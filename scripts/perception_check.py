"""Phase 4b check: costmap inputs against the world's ground truth (worlds/obstacles.json + Isaac true pose).

Run (sim --gt-csv CSV + base.launch.py + perception.launch.py + husky_navigation livox_slam_launch.py):
    python3 scripts/perception_check.py --gt-csv CSV
Turns to the nearest obstacle and drives to ~2.5 m from it (steering on the true pose), holds, then checks:
- rates: /scan, /oak/points, /perception/mask, /perception/drivable_points
- /scan:       beam hits land on obstacle footprints (world xy via the true pose)
- /oak/points: points 0.1-1.5 m above the ground within 4 m (what voxel_layer marks) land on obstacles
- drivable:    points lie on the ground and outside every obstacle
Exit 0 = all pass.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import sensor_msgs_py.point_cloud2 as pc2
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, LaserScan, PointCloud2
from tf2_ros import Buffer, TransformListener

REPO = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--gt-csv", required=True)
ap.add_argument("--stop-at", type=float, default=2.5, help="m from the nearest obstacle surface")
ap.add_argument("--hold", type=float, default=20.0, help="sim seconds of recording")
ap.add_argument("--save", default="", help="save scan hits + robot pose to this .npz for diagnosis")
args = ap.parse_args()
OBS = json.loads((REPO / "worlds" / "obstacles.json").read_text())
HULLS = [np.array(h["xy"]) for h in OBS["hulls"]]
SEGS_A = np.concatenate(HULLS)
SEGS_B = np.concatenate([np.roll(h, -1, 0) for h in HULLS])


def dist_to_obstacles(P):
    """(N,2) world xy -> distance to the nearest footprint edge (0 inside a footprint)."""
    P = np.asarray(P, float).reshape(-1, 2)
    out = np.empty(len(P))
    AB = SEGS_B - SEGS_A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    for i0 in range(0, len(P), 2000):
        Q = P[i0:i0 + 2000]
        t = np.clip(((Q[:, None] - SEGS_A[None]) * AB[None]).sum(2) / L2, 0, 1)
        d = np.linalg.norm(Q[:, None] - (SEGS_A[None] + t[..., None] * AB[None]), axis=2).min(1)
        for h in HULLS:  # inside a convex footprint -> 0
            e = np.roll(h, -1, 0) - h
            rel = Q[:, None] - h[None]
            inside = ((e[None, :, 0] * rel[..., 1] - e[None, :, 1] * rel[..., 0]) >= 0).all(1)
            d[inside] = 0.0
        out[i0:i0 + 2000] = d
    return out


def quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gt_rows():
    return np.loadtxt(args.gt_csv, delimiter=",", skiprows=1)


def T_world_imu(gt, t):
    r = gt[np.argmin(np.abs(gt[:, 0] - t))]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_R(*r[4:8]), r[1:4]
    return T


def tf_mat(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_R(q.w, q.x, q.y, q.z), (t.x, t.y, t.z)
    return T


class Check(Node):
    def __init__(self):
        super().__init__("perception_check", parameter_overrides=[rclpy.parameter.Parameter(
            "use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        rel = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        self.now, self.rec = None, False
        self.msgs = {k: [] for k in ("scan", "oak", "mask", "drv", "ndrv")}
        self.create_subscription(Clock, "/clock", self.on_clock, rel)
        self.create_subscription(LaserScan, "/scan", lambda m: self.keep("scan", m), qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/oak/points", lambda m: self.keep("oak", m), qos_profile_sensor_data)
        self.create_subscription(Image, "/perception/mask", lambda m: self.keep("mask", m), rel)  # 1 MB: reliable
        self.create_subscription(PointCloud2, "/perception/drivable_points", lambda m: self.keep("drv", m),
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/perception/non_drivable_points", lambda m: self.keep("ndrv", m),
                                 qos_profile_sensor_data)
        self.pub = self.create_publisher(Twist, "/cmd_vel", rel)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)

    def on_clock(self, m):
        self.now = m.clock.sec + m.clock.nanosec * 1e-9

    def keep(self, k, m):
        if self.rec:
            self.msgs[k].append((self.now, m))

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
while n.now is None or n.now < 20.0:  # stack up, FAST-LIO settled, model loaded
    rclpy.spin_once(n, timeout_sec=0.1)
    if time.time() - w0 > 600:
        sys.exit("sim clock never reached 20 s")

# --- approach the nearest obstacle on the true pose ---
gt = gt_rows()
T = T_world_imu(gt, gt[-1, 0])
xy = T[:2, 3]
cent = np.array([h.mean(0) for h in HULLS])
k = int(np.argmin(np.linalg.norm(cent - xy, axis=1)))
target = cent[k]
print(f"[info] target obstacle {OBS['hulls'][k]['name']} centre {target.round(2)}, "
      f"{dist_to_obstacles([xy])[0]:.2f} m from the robot's nearest obstacle surface", flush=True)
t_go = time.time()
while time.time() - t_go < 900:
    gt = gt_rows()
    T = T_world_imu(gt, gt[-1, 0])
    xy, yaw = T[:2, 3], math.atan2(T[1, 0], T[0, 0])
    err = math.atan2(*(target - xy)[::-1]) - yaw
    err = math.atan2(math.sin(err), math.cos(err))
    d = float(np.min(np.linalg.norm(HULLS[k] - xy, axis=1)))
    if d <= args.stop_at and abs(err) < 0.15:
        break
    n.cmd(0.0 if abs(err) > 0.3 else 0.4 * (d > args.stop_at), max(-1.0, min(1.0, 2.0 * err)))
    rclpy.spin_once(n, timeout_sec=0.05)
n.cmd(0.0, 0.0)
t_hold = n.now + 2.0
while n.now < t_hold:
    rclpy.spin_once(n, timeout_sec=0.05)
print(f"[info] holding {d:.2f} m from {OBS['hulls'][k]['name']}, heading error {math.degrees(err):.1f} deg", flush=True)

n.rec = True
t0 = n.now
while n.now < t0 + args.hold:
    n.cmd(0.0, 0.0)
    rclpy.spin_once(n, timeout_sec=0.05)
n.rec = False
t1 = n.now
tfs = {}
for fr in ("oak_rgb_camera_optical_frame", "base_link", "base_footprint"):
    tfs[fr] = tf_mat(n.tf.lookup_transform("livox_imu_link", fr, Time()))
n.destroy_node()
rclpy.shutdown()
gt = gt_rows()

# --- rates ---
for key, topic, lo in (("scan", "/scan", 8), ("oak", "/oak/points", 8), ("mask", "/perception/mask", 0.3),
                       ("drv", "/perception/drivable_points", 0.3)):
    c = len(n.msgs[key])
    check(f"{topic} rate", c / (t1 - t0) >= lo, f"{c / (t1 - t0):.2f} Hz sim ({c} in {t1 - t0:.0f} s)")


def to_world(xyz, frame, stamp):
    T = T_world_imu(gt, stamp) @ tfs[frame]
    return (T[:3, :3] @ xyz.T).T + T[:3, 3]


def ground_z(Pw):  # terrain height under the robot ~ base_footprint height (flat near the robot)
    T = T_world_imu(gt, t0) @ tfs["base_footprint"]
    return T[2, 3]


# --- /scan ---
hits = []
for t, m in n.msgs["scan"][::5]:
    r = np.array(m.ranges)
    a = m.angle_min + np.arange(len(r)) * m.angle_increment
    ok = np.isfinite(r) & (r > m.range_min) & (r < 15.0)
    P = np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(ok.sum())]
    hits.append(to_world(P, m.header.frame_id or "base_footprint", t)[:, :2])
hits = np.concatenate(hits) if hits else np.zeros((0, 2))
d = dist_to_obstacles(hits)
# tree footprints come from the geometry below 0.8 m (scenery.TREE_COLLIDER_Z) but /scan slices up to 1.0 m:
# branches in 0.8-1.0 m reach just past the footprint (measured 2026-12-14: 0.90-1.24 m from a trunk centre)
TREE_HULLS = [h for h, o in zip(HULLS, OBS["hulls"]) if o["name"].startswith("Tree")]
tree_c = np.array([h.mean(0) for h in TREE_HULLS])
tree_r = np.array([np.linalg.norm(h - h.mean(0), axis=1).max() for h in TREE_HULLS])
near_tree = (np.linalg.norm(hits[:, None] - tree_c[None], axis=2) - tree_r[None]).min(1) < 0.5 if len(hits) else np.zeros(0, bool)
frac = float(((d < 0.3) | near_tree).mean()) if len(d) else 0.0
if args.save:
    rx = T_world_imu(gt, t0)[:3, 3]
    np.savez(args.save, hits=hits, d=d, robot=rx)
    off = hits[d >= 0.3]
    if len(off):
        cent = np.array([h.mean(0) for h in HULLS])
        near = [OBS["hulls"][int(np.argmin(np.linalg.norm(cent - p, axis=1)))]["name"].rstrip("0123456789_") for p in off]
        kinds, counts = np.unique(near, return_counts=True)
        print(f"[info] off-obstacle scan hits by nearest obstacle kind: {dict(zip(kinds, counts.tolist()))}; "
              f"range from robot: median {np.median(np.linalg.norm(off - rx[:2], axis=1)):.1f} m", flush=True)
check("/scan hits on obstacles (0.3 m; trees 0.5 m for branches above the footprint; beams < 15 m)",
      frac >= 0.9 and len(d) > 0,
      f"{100 * frac:.1f}% of {len(d)} hits, median off {np.median(d) if len(d) else float('nan'):.3f} m")

# --- /oak/points (what voxel_layer marks: 0.1-1.5 m above the ground, within 4 m) ---
g = ground_z(None)
obs_pts, n_ground = [], 0
for t, m in n.msgs["oak"][::5]:
    P = pc2.read_points_numpy(m, field_names=("x", "y", "z"), skip_nans=True)
    P = P[np.linalg.norm(P, axis=1) < 4.0]
    Pw = to_world(P, m.header.frame_id, t)
    # depth_to_points (sim) shapes the cloud so that in base_footprint z = height above the local ground
    Pb = (tfs["base_footprint"][:3, :3].T @ (tfs[m.header.frame_id][:3, :3] @ P.T + (tfs[m.header.frame_id][:3, 3] - tfs["base_footprint"][:3, 3])[:, None])).T
    h = Pb[:, 2]
    obs_pts.append(Pw[(h > 0.1) & (h < 1.5), :2])
    n_ground += int((np.abs(h) < 0.1).sum())
obs_pts = np.concatenate(obs_pts) if obs_pts else np.zeros((0, 2))
d = dist_to_obstacles(obs_pts)
frac = float((d < 0.3).mean()) if len(d) else 0.0
check("/oak/points obstacle points on obstacles (within 0.3 m)", len(d) > 100 and frac >= 0.9,
      f"{100 * frac:.1f}% of {len(d)} points, {n_ground} ground points")

# --- drivable points: on the ground, outside obstacles ---
drv = []
for t, m in n.msgs["drv"]:
    P = pc2.read_points_numpy(m, field_names=("x", "y", "z"), skip_nans=True)
    drv.append(to_world(P[::10], m.header.frame_id, t))  # every 10th point: plenty, keeps the check fast
drv = np.concatenate(drv) if drv else np.zeros((0, 3))
if len(drv):
    hz = drv[:, 2] - g
    d = dist_to_obstacles(drv[:, :2])
    check("drivable points on the ground", abs(np.median(hz)) < 0.1,
          f"median height {np.median(hz):+.3f} m, p95 |h| {np.percentile(np.abs(hz), 95):.3f} m, {len(drv)} points")
    # inside a footprint at ground level = ground under a rock's overhang (its convex footprint reaches past
    # the base): harmless. Inside AND raised = model D calling an obstacle's surface drivable: a model error.
    raised = (d == 0) & (hz > 0.15)
    check("drivable points on obstacles (inside a footprint, > 0.15 m above ground)", raised.mean() < 0.01,
          f"{100 * raised.mean():.2f}% (all inside a footprint: {100 * (d == 0).mean():.2f}%, "
          f"of those at ground level: {100 * ((d == 0) & ~raised).sum() / max(1, (d == 0).sum()):.0f}%)")
else:
    check("drivable points", False, "none received")
ndrv = sum(m.width * m.height for _, m in n.msgs["ndrv"])
print(f"[info] non-drivable points received: {ndrv}", flush=True)
sys.exit(0 if all(results) else 1)
