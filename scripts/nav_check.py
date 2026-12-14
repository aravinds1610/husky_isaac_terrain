"""Phase 4c check: Nav2 drives the robot through the obstacle field, judged on Isaac's ground truth.

Run (sim --gt-csv CSV + base.launch.py + perception.launch.py +
     husky_navigation autonomy.launch.py use_sim_time:=true scan_cloud:=/cloud_ground_relative):
    python3 scripts/nav_check.py --gt-csv CSV --out DIR
Sends NavigateToPose goals in `map` (= the robot's start pose: SLAM and odom start there), given in WORLD
coordinates and converted with the true start pose. Default: a point ~20 m into the field, then the far
goal (/World/GoalPoint). For each goal: Nav2 result, true distance to the goal, time, and the closest
approach of the robot's footprint (1.0 x 0.7 m) to any obstacle footprint (worlds/obstacles.json).
Writes DIR/nav_path.png (top-down: obstacles, true path). Exit 0 = every goal reached without contact.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from tf2_ros import Buffer, TransformListener

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from check_lib import HULLS, OBS, base_pose, dist_to_obstacles  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gt-csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--goals", default="-30,-30;goal", help="world x,y pairs; 'goal' = /World/GoalPoint")
ap.add_argument("--tol", type=float, default=1.0, help="m: true distance that counts as reached")
ap.add_argument("--sim-budget", type=float, default=12.0, help="sim seconds allowed per metre of straight line")
ap.add_argument("--leg", type=float, default=25.0,
                help="m: farther goals are split into waypoints this far apart (the global costmap is a 60 m window)")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
FOOT = np.array([[0.5, 0.35], [0.5, -0.35], [-0.5, -0.35], [-0.5, 0.35]])  # navigation_params.yaml footprint


def footprint_clearance(xy, yaw):
    """Smallest distance from the robot footprint to any obstacle footprint (0 = contact)."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    t = np.linspace(0, 1, 11)[:-1, None]
    edge = np.concatenate([FOOT[i] + t * (FOOT[(i + 1) % 4] - FOOT[i]) for i in range(4)])
    d = float(dist_to_obstacles(edge @ R.T + xy).min())
    # an obstacle vertex inside the footprint is contact too (small rock under the robot)
    near = [h for h in HULLS if np.linalg.norm(h.mean(0) - xy) < 3.0]
    for h in near:
        local = (h - xy) @ R
        if ((np.abs(local[:, 0]) <= 0.5) & (np.abs(local[:, 1]) <= 0.35)).any():
            return 0.0
    return d


class Nav(Node):
    def __init__(self):
        super().__init__("nav_check", parameter_overrides=[rclpy.parameter.Parameter(
            "use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        self.now = None
        self.create_subscription(Clock, "/clock", self.on_clock,
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.ac = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.costmap = None
        self.create_subscription(OccupancyGrid, "/local_costmap/costmap", lambda m: setattr(self, "costmap", m),
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)

    def pose_in(self, frame):
        """base_link (x, y) in `frame`, or None."""
        try:
            t = self.tf.lookup_transform(frame, "base_link", Time()).transform.translation
            return np.array([t.x, t.y])
        except Exception:
            return None

    def on_clock(self, m):
        self.now = m.clock.sec + m.clock.nanosec * 1e-9


def gt_rows():
    return np.loadtxt(args.gt_csv, delimiter=",", skiprows=1)


rclpy.init()
n = Nav()
w0 = time.time()
while not n.ac.wait_for_server(timeout_sec=1.0):
    rclpy.spin_once(n, timeout_sec=0.1)
    if time.time() - w0 > 900:
        sys.exit("navigate_to_pose action server never came up")
while n.now is None or n.now < 30.0:  # Nav2 active, SLAM has a first map
    rclpy.spin_once(n, timeout_sec=0.1)
print(f"[info] Nav2 up after {time.time() - w0:.0f} s wall, sim {n.now:.1f} s", flush=True)

gt = gt_rows()
xy0, yaw0 = base_pose(gt, gt[-1, 0])  # map/odom origin = where the robot started (it has not moved)
R0 = np.array([[math.cos(yaw0), math.sin(yaw0)], [-math.sin(yaw0), math.cos(yaw0)]])

goals = []
for g in args.goals.split(";"):
    goals.append(np.array(OBS["goal"], float) if g == "goal" else np.array([float(v) for v in g.split(",")]))


TREE_C = np.array([h.mean(0) for h, o in zip(HULLS, OBS["hulls"]) if o["name"].startswith("Tree")])


def free_spot(p, clear=1.5, canopy=4.0):
    """Nearest point to p (0.25 m search grid, up to 8 m) at least `clear` from every obstacle footprint and
    `canopy` from every tree centre: a waypoint an operator would click in RViz. Tree footprints are trunks
    only; their canopies reach ~3 m and the sensors mark them, so a waypoint under one is unreachable
    (2026-12-14: Nav2 circled such a waypoint for 330 s)."""
    def ok_at(C):
        return (dist_to_obstacles(C) >= clear) & (np.linalg.norm(C[:, None] - TREE_C[None], axis=2).min(1) >= canopy)
    if ok_at(np.array([p]))[0]:
        return p
    g = np.arange(-8, 8.01, 0.25)
    C = p + np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    C = C[np.argsort(np.linalg.norm(C - p, axis=1))]
    ok = np.where(ok_at(C))[0]
    return C[ok[0]] if len(ok) else p


# split far goals into legs (waypoints); the final point of each requested goal is kept exactly
legs, last = [], np.array(base_pose(gt_rows(), gt_rows()[-1, 0])[0])
for gw in goals:
    n_leg = max(1, int(math.ceil(np.linalg.norm(gw - last) / args.leg)))
    for i in range(1, n_leg):
        legs.append((free_spot(last + (gw - last) * i / n_leg), False))
    legs.append((gw, True))
    last = gw
print(f"[info] {len(goals)} goals -> {len(legs)} legs: " + "; ".join(f"{p.round(1).tolist()}" for p, _ in legs), flush=True)

def save_costmap(cm, xy, yaw, path, goal_w=None):
    """Local costmap (odom = start frame here) as an image, true obstacle outlines and robot drawn on top."""
    if cm is None:
        print("[info]   no local costmap received", flush=True)
        return
    from PIL import Image, ImageDraw
    w, h, res = cm.info.width, cm.info.height, cm.info.resolution
    ox, oy = cm.info.origin.position.x, cm.info.origin.position.y
    a = np.array(cm.data, np.int16).reshape(h, w)
    img = np.full((h, w, 3), 255, np.uint8)
    img[a > 0] = np.stack([255 - a[a > 0] * 2] * 3, -1).clip(0, 255)
    img[a >= 99] = (0, 0, 0)
    img[a < 0] = (200, 200, 255)
    im = Image.fromarray(img[::-1]).resize((w * 4, h * 4), Image.NEAREST)
    d = ImageDraw.Draw(im)
    Rw = R0  # world -> start (odom) frame

    def px(pw):
        po = Rw @ (np.asarray(pw) - xy0)
        return ((po[0] - ox) / res * 4, (h - (po[1] - oy) / res) * 4)
    for hull in HULLS:
        if np.linalg.norm(hull.mean(0) - xy) < 6:
            d.polygon([px(p) for p in hull], outline=(0, 160, 0), width=2)
    if goal_w is not None:
        gx, gy = px(goal_w)
        d.ellipse([gx - 8, gy - 8, gx + 8, gy + 8], outline=(0, 0, 230), width=3)
    c, s_ = math.cos(yaw), math.sin(yaw)
    d.polygon([px(xy + np.array([[c, -s_], [s_, c]]) @ f) for f in FOOT], outline=(220, 0, 0), width=2)
    im.save(path)
    print(f"[info]   costmap snapshot: {path} (black lethal, grey inflation, green = true obstacle outline, red = robot, blue = goal)", flush=True)


results, segments, clears = [], [], []
for gi, (gw, final) in enumerate(legs):
    gt = gt_rows()
    start_xy, _ = base_pose(gt, gt[-1, 0])
    gm = R0 @ (gw - xy0)
    head = math.atan2(*(gw - start_xy)[::-1]) - yaw0
    goal = NavigateToPose.Goal()
    goal.pose = PoseStamped()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x, goal.pose.pose.position.y = float(gm[0]), float(gm[1])
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(head / 2), math.cos(head / 2)
    budget = args.sim_budget * float(np.linalg.norm(gw - start_xy)) + 60
    print(f"[info] goal {gi + 1}: world {gw.round(1)} = map {gm.round(2)}, "
          f"{np.linalg.norm(gw - start_xy):.1f} m straight, budget {budget:.0f} s sim", flush=True)
    t_start = n.now
    fut = n.ac.send_goal_async(goal)
    while not fut.done():
        rclpy.spin_once(n, timeout_sec=0.1)
    gh = fut.result()
    if not gh.accepted:
        print("[FAIL] goal rejected", flush=True)
        results.append(False)
        break
    res = gh.get_result_async()
    last_print = last_contact_check = n.now
    snapped = stuck_snapped = False
    best_d, best_t = float("inf"), n.now
    while not res.done():
        rclpy.spin_once(n, timeout_sec=0.1)
        if n.now - last_contact_check > 2.0 and not snapped:
            last_contact_check = n.now
            gtc = gt_rows()
            xy, yaw = base_pose(gtc, gtc[-1, 0])
            dg = float(np.linalg.norm(gw - xy))
            if dg < best_d - 0.3:
                best_d, best_t = dg, n.now
            if n.now - best_t > 60 and not stuck_snapped:
                stuck_snapped = True
                print(f"[info]   STUCK at t+{n.now - t_start:.0f} s sim, base {xy.round(2)}, {dg:.2f} m to go: saving local costmap", flush=True)
                save_costmap(n.costmap, xy, yaw, OUT / f"costmap_stuck_leg{gi + 1}.png", gw)
            if footprint_clearance(xy, yaw) < 0.05:
                snapped = True
                print(f"[info]   CONTACT at t+{n.now - t_start:.0f} s sim, base {xy.round(2)}: saving local costmap", flush=True)
                save_costmap(n.costmap, xy, yaw, OUT / f"costmap_contact_leg{gi + 1}.png", gw)
        if n.now - last_print > 30:
            gt = gt_rows()
            xy, _ = base_pose(gt, gt[-1, 0])
            print(f"[info]   t+{n.now - t_start:.0f} s sim: {np.linalg.norm(gw - xy):.1f} m to go", flush=True)
            last_print = n.now
        if n.now - t_start > budget:
            print("[info]   sim-time budget used up: cancelling", flush=True)
            c = gh.cancel_goal_async()
            while not c.done():
                rclpy.spin_once(n, timeout_sec=0.1)
            break
    status = res.result().status if res.done() else GoalStatus.STATUS_CANCELED
    t_end = n.now
    gt = gt_rows()
    seg = gt[(gt[:, 0] >= t_start) & (gt[:, 0] <= t_end)]
    poses = [base_pose(seg, t) for t in seg[::30, 0]] or [base_pose(gt, t_end)]  # every 0.5 s sim
    clear = min(footprint_clearance(p, y) for p, y in poses)
    clears.append(clear)
    xy_end, _ = base_pose(gt, t_end)
    for _ in range(20):
        rclpy.spin_once(n, timeout_sec=0.05)
    true_start = R0 @ (xy_end - xy0)  # truth in the start frame (= where map and odom began)
    loc = []
    for fr in ("map", "odom"):
        e = n.pose_in(fr)
        loc.append(f"{fr} error {np.linalg.norm(e - true_start):.2f} m" if e is not None else f"{fr} n/a")
    print(f"[info]   localization at leg end: " + ", ".join(loc), flush=True)
    d_goal = float(np.linalg.norm(gw - xy_end))
    path_len = float(sum(np.linalg.norm(poses[i + 1][0] - poses[i][0]) for i in range(len(poses) - 1)))
    segments.append(np.array([p for p, _ in poses]))
    status_name = {GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED", GoalStatus.STATUS_ABORTED: "ABORTED",
                   GoalStatus.STATUS_CANCELED: "CANCELED"}.get(status, str(status))
    ok = status == GoalStatus.STATUS_SUCCEEDED and d_goal <= (args.tol if final else 2.0) and clear > 0.0
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {'goal' if final else 'waypoint'} {gi + 1}: Nav2 {status_name}, true distance to goal {d_goal:.2f} m, "
          f"{path_len:.1f} m driven in {t_end - t_start:.0f} s sim, closest footprint-obstacle {clear:.2f} m",
          flush=True)
    if status != GoalStatus.STATUS_SUCCEEDED:
        break  # Nav2 itself gave up; a succeeded leg outside tolerance is recorded and the run goes on
n.destroy_node()
rclpy.shutdown()

try:  # top-down map: obstacles black, path red, goals blue
    from PIL import Image, ImageDraw
    size, px = OBS["size"], 8  # 8 px per metre
    img = Image.new("RGB", (int(size * px), int(size * px)), "white")
    d = ImageDraw.Draw(img)
    to_px = lambda p: ((p[0] + size / 2) * px, (size / 2 - p[1]) * px)  # noqa: E731
    for h in HULLS:
        d.polygon([to_px(p) for p in h], fill="black")
    for s in segments:
        d.line([to_px(p) for p in s], fill=(220, 0, 0), width=3)
    for gw, _ in legs:
        x, y = to_px(gw)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 0, 220), width=3)
    img.save(OUT / "nav_path.png")
    print(f"[info] path map: {OUT / 'nav_path.png'}", flush=True)
except ImportError:
    pass
if results and all(results) and len(results) == len(legs):
    print(f"[PASS] all {len(goals)} goals reached: {sum(np.linalg.norm(np.diff(sg, axis=0), axis=1).sum() for sg in segments):.1f} m "
          f"driven, closest footprint-obstacle over the whole run {min(clears):.2f} m",
          flush=True)
sys.exit(0 if results and all(results) and len(results) == len(legs) else 1)
