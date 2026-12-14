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
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from check_lib import HULLS, OBS, base_pose, dist_to_obstacles  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gt-csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--goals", default="-30,-30;goal", help="world x,y pairs; 'goal' = /World/GoalPoint")
ap.add_argument("--tol", type=float, default=1.0, help="m: true distance that counts as reached")
ap.add_argument("--sim-budget", type=float, default=12.0, help="sim seconds allowed per metre of straight line")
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

results, segments = [], []
for gi, gw in enumerate(goals):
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
    last_print = n.now
    while not res.done():
        rclpy.spin_once(n, timeout_sec=0.1)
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
    xy_end, _ = base_pose(gt, t_end)
    d_goal = float(np.linalg.norm(gw - xy_end))
    path_len = float(sum(np.linalg.norm(poses[i + 1][0] - poses[i][0]) for i in range(len(poses) - 1)))
    segments.append(np.array([p for p, _ in poses]))
    status_name = {GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED", GoalStatus.STATUS_ABORTED: "ABORTED",
                   GoalStatus.STATUS_CANCELED: "CANCELED"}.get(status, str(status))
    ok = status == GoalStatus.STATUS_SUCCEEDED and d_goal <= args.tol and clear > 0.0
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] goal {gi + 1}: Nav2 {status_name}, true distance to goal {d_goal:.2f} m, "
          f"{path_len:.1f} m driven in {t_end - t_start:.0f} s sim, closest footprint-obstacle {clear:.2f} m",
          flush=True)
    if not ok:
        break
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
    for gw in goals:
        x, y = to_px(gw)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 0, 220), width=3)
    img.save(OUT / "nav_path.png")
    print(f"[info] path map: {OUT / 'nav_path.png'}", flush=True)
except ImportError:
    pass
sys.exit(0 if results and all(results) and len(results) == len(goals) else 1)
