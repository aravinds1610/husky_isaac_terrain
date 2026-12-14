"""Scripted drive for run_sim.py --drive: follow worlds/drive_route.json with the ground-truth pose.

This is a test harness, not the robot's controller: it steers from Isaac's true pose (pure pursuit,
skid-steer wheel speeds) so FAST-LIO can be compared with ground truth on a known trajectory.
Every frame it logs the true pose of livox_imu_link (FAST-LIO's body frame) against sim time.
"""
import json
import math
from pathlib import Path

import numpy as np
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Usd, UsdGeom

ROOT = "/World/Husky/Geometry/base_link/chassis_link"  # articulation root (as ros_graph.py)
IMU_NAME = "livox_imu_link"
ROUTE = Path(__file__).resolve().parent.parent / "worlds" / "drive_route.json"
WHEEL_R = 0.1651        # m, robot/a300.urdf wheel cylinder
TRACK = 0.562           # m, Clearpath a300.urdf.xacro wheel_track
LOOKAHEAD = 1.5         # m, pure pursuit
W_MAX = 0.8             # rad/s
TURN_IN_PLACE = math.radians(60)  # heading error above which the robot stops and turns


def quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


def world(prim):  # USD row-vector matrix -> 4x4 column-vector numpy
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


class RouteDriver:
    def __init__(self, stage, start_s, dist_m, speed, gt_csv):
        self.start_s, self.speed = start_s, speed
        root = stage.GetPrimAtPath(ROOT)
        imu = next(q for q in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if q.GetName() == IMU_NAME)
        self.T_root_imu = np.linalg.inv(world(root)) @ world(imu)  # rigid, from the authored pose
        xy = np.array(json.loads(ROUTE.read_text())["xy"])
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        self.route = xy[cum <= dist_m]
        self.idx, self.done, self.driven, self.last_xy, self.t_go = 0, False, 0.0, None, None
        self.csv = open(gt_csv, "w") if gt_csv else None
        if self.csv:
            self.csv.write("t,x,y,z,qw,qx,qy,qz\n")
        print(f"[drive] {len(self.route)} route points, {cum[cum <= dist_m][-1]:.1f} m, start after "
              f"{start_s:.0f} s sim at {speed} m/s")

    def attach(self):  # after the timeline plays (the physics view must exist)
        self.robot = Articulation(ROOT)
        names = list(self.robot.dof_names)
        self.left = [i for i, n in enumerate(names) if "left_wheel" in n]
        self.right = [i for i, n in enumerate(names) if "right_wheel" in n]
        self.n_dof = len(names)
        print(f"[drive] dofs {names}: left {self.left}, right {self.right}")

    def wheels(self, v, w):
        tgt = np.zeros((1, self.n_dof), np.float32)
        tgt[0, self.left] = (v - w * TRACK / 2) / WHEEL_R
        tgt[0, self.right] = (v + w * TRACK / 2) / WHEEL_R
        self.robot.set_dof_velocity_targets(tgt)

    def step(self):
        t = SimulationManager.get_simulation_time()
        p, q = self.robot.get_world_poses()
        p, q = p.numpy()[0], q.numpy()[0]
        W = np.eye(4)
        W[:3, :3], W[:3, 3] = quat_to_R(*q), p
        I = W @ self.T_root_imu
        if self.csv:
            self.csv.write(f"{t:.6f}," + ",".join(f"{v:.6f}" for v in (*I[:3, 3], *R_to_quat(I[:3, :3]))) + "\n")
            self.csv.flush()  # read live by the stack checks (stack_test.sh)
        if self.last_xy is not None:
            self.driven += float(np.linalg.norm(p[:2] - self.last_xy))
        self.last_xy = p[:2].copy()
        if t < self.start_s or self.done:
            return
        if self.t_go is None:
            self.t_go, self.d_go = t, self.driven
            print(f"[drive] go at {t:.1f} s sim")
        yaw = math.atan2(W[1, 0], W[0, 0])
        d = np.linalg.norm(self.route - p[:2], axis=1)
        self.idx = max(self.idx, int(np.argmin(d[self.idx:self.idx + 50])) + self.idx)
        if self.idx >= len(self.route) - 2 and d[-1] < 0.3:
            self.wheels(0, 0)
            self.done = True
            dur = t - self.t_go
            print(f"[drive] done at {t:.1f} s sim: {self.driven - self.d_go:.1f} m in {dur:.1f} s "
                  f"(mean {(self.driven - self.d_go) / dur:.2f} m/s)")
            return
        ahead = np.where(d[self.idx:] >= LOOKAHEAD)[0]
        tgt = self.route[self.idx + ahead[0]] if len(ahead) else self.route[-1]
        alpha = math.atan2(tgt[1] - p[1], tgt[0] - p[0]) - yaw
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        if abs(alpha) > TURN_IN_PLACE:
            self.wheels(0.0, math.copysign(0.6, alpha))
        else:
            self.wheels(self.speed, float(np.clip(2 * self.speed * math.sin(alpha) / LOOKAHEAD, -W_MAX, W_MAX)))

    def close(self):
        if self.csv:
            self.csv.close()
        if not self.done and math.isfinite(self.start_s):
            print(f"[drive] NOT finished: {self.driven:.1f} m driven, route index {self.idx}/{len(self.route)}")
