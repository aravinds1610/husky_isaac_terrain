"""Physics check: load the world, play ~4 s headless, verify the Husky settles on its spawn pad.

Run:  ~/isaacsim/python.sh scripts/sim_check.py      Exit 0 = all pass.
"""
import os
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

WORLD = Path(__file__).resolve().parent.parent / "worlds" / "terrain.usd"
ROOT = "/World/Husky/Geometry/base_link/chassis_link"  # articulation root (from the import)
SIM_TIME = 4.0  # s

results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


ok_open, stage = stage_utils.open_stage(str(WORLD))
check("world opens", ok_open, str(WORLD))

# expected resting height of the root: its height above the robot's lowest point
robot_prim = stage.GetPrimAtPath("/World/Husky")
bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
low = bbc.ComputeWorldBound(robot_prim).ComputeAlignedRange().GetMin()[2]
root0 = UsdGeom.Xformable(stage.GetPrimAtPath(ROOT)).ComputeLocalToWorldTransform(
    Usd.TimeCode.Default()).ExtractTranslation()
expect_z = root0[2] - low  # pad is at z = 0
# OAK optical frame height above the root (rigid), to get the camera's height above ground after settling
cam_prim = next((q for q in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
                 if q.GetName() == "oak_rgb_camera_optical_frame"), None)
cam_dz = (UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
          .ExtractTranslation()[2] - root0[2]) if cam_prim else None

robot = Articulation(ROOT)
timeline = omni.timeline.get_timeline_interface()
timeline.play()
app.update()

masses = robot.get_link_masses().numpy().ravel()
print(f"[info] {len(masses)} links, total mass {masses.sum():.1f} kg; per link: "
      + ", ".join(f"{n}={m:.2f}" for n, m in zip(robot.link_names, masses)))
print(f"[info] dofs: {robot.dof_names}")

dt = SimulationManager.get_physics_dt()
traj = []  # (sim time, x, y, z, tilt deg)
# count steps instead of reading the timeline clock: the world sets no end time,
# so the timeline clock is not a reliable stop condition
n_steps = int(np.ceil(SIM_TIME / dt))
for k in range(n_steps):
    app.update()
    t = (k + 1) * dt
    p, q = robot.get_world_poses()
    p, q = p.numpy()[0], q.numpy()[0]
    w, x, y, z = q
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    traj.append((t, *p, tilt))
traj = np.array(traj)
print(f"[info] timeline clock after {n_steps} steps: {timeline.get_current_time():.3f} s")
timeline.stop()

print(f"[info] physics dt {dt:.4f} s, {len(traj)} frames, sim time {traj[-1,0]:.2f} s")
start, end = np.array(root0), traj[-1]
late = traj[traj[:, 0] >= SIM_TIME - 1.0]
check("did not fall through", end[3] > 0.0, f"final root z {end[3]:.3f} m")
check("resting on wheels", abs(end[3] - expect_z) < 0.02,
      f"root z {end[3]:.3f} m, expected {expect_z:.3f} m (root above lowest point)")
check("level", end[4] < 2.0, f"tilt {end[4]:.2f} deg")
drift = float(np.hypot(end[1] - start[0], end[2] - start[1]))
check("no sliding", drift < 0.05, f"xy drift {drift:.3f} m")
if cam_dz is None:
    check("OAK at real camera height", False, "oak_rgb_camera_optical_frame not found")
else:  # model D's real robot: camera 0.1323 + 0.725 = 0.857 m above ground
    cam_h = end[3] + cam_dz
    check("OAK at real camera height", abs(cam_h - 0.857) < 0.01, f"{cam_h:.3f} m above ground (real 0.857 m)")
zr = float(np.ptp(late[:, 3]))
check("settled", zr < 0.002, f"z range over last 1 s {zr*1000:.2f} mm")

ok = all(results)
print("RESULT:", "ALL PASS" if ok else "FAILURES")
sys.stdout.flush()
os._exit(0 if ok else 1)
