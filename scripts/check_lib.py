"""Ground-truth helpers shared by the live checks: obstacle footprints and the true base_link pose."""
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OBS = json.loads((REPO / "worlds" / "obstacles.json").read_text())  # written by check_world.py
HULLS = [np.array(h["xy"]) for h in OBS["hulls"]]
_A = np.concatenate(HULLS)
_B = np.concatenate([np.roll(h, -1, 0) for h in HULLS])
_BOX = np.array([np.r_[h.min(0), h.max(0)] for h in HULLS])
T_BASE_IMU = np.array([-0.2578, 0.0233])  # livox_imu_link (the logged pose) in base_link, x y


def dist_to_obstacles(P):
    """(N,2) world xy -> distance to the nearest obstacle footprint (0 inside one)."""
    P = np.asarray(P, float).reshape(-1, 2)
    AB = _B - _A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    out = np.empty(len(P))
    for i0 in range(0, len(P), 1000):
        Q = P[i0:i0 + 1000]
        t = np.clip(((Q[:, None] - _A[None]) * AB[None]).sum(2) / L2, 0, 1)
        d = np.linalg.norm(Q[:, None] - (_A[None] + t[..., None] * AB[None]), axis=2).min(1)
        lo, hi = Q.min(0), Q.max(0)
        for k in np.where((_BOX[:, 0] <= hi[0]) & (_BOX[:, 2] >= lo[0]) & (_BOX[:, 1] <= hi[1]) & (_BOX[:, 3] >= lo[1]))[0]:
            h = HULLS[k]
            e = np.roll(h, -1, 0) - h
            rel = Q[:, None] - h[None]
            d[((e[None, :, 0] * rel[..., 1] - e[None, :, 1] * rel[..., 0]) >= 0).all(1)] = 0.0
        out[i0:i0 + 1000] = d
    return out


def base_pose(gt, t):
    """True base_link (x, y) and yaw at sim time t from run_sim.py's --gt-csv rows (t, imu x y z, qw qx qy qz)."""
    r = gt[np.argmin(np.abs(gt[:, 0] - t))]
    qw, qx, qy, qz = r[4:8]
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    c, s = math.cos(yaw), math.sin(yaw)
    return r[1:3] - np.array([[c, -s], [s, c]]) @ T_BASE_IMU, yaw
