"""Render PNG snapshots of the world from fixed viewpoints, headless (visual check).

Run:  ~/isaacsim/python.sh scripts/render_views.py      Out: renders/<view>.png
Cameras are added in memory only; the world file is not modified.
"""
import math
import os
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORLD = ROOT / "worlds" / "terrain.usd"
OUT = ROOT / "renders"
RES = (1280, 720)
WARMUP = 60  # app updates so meshes, materials and lighting finish loading

ok_open, stage = stage_utils.open_stage(str(WORLD))
if not ok_open:
    print("[render] could not open world"); sys.stdout.flush(); os._exit(1)

# robot pose from the stage: position and heading
husky = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Husky")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
rp = np.array(husky.ExtractTranslation())
fwd = np.array(husky.TransformDir(Gf.Vec3d(1, 0, 0)))
fwd[2] = 0
fwd /= np.linalg.norm(fwd)
left = np.array([-fwd[1], fwd[0], 0.0])
base = np.array([rp[0], rp[1], 0.0])
up = np.array([0, 0, 1.0])

# name: (eye, target, focal length mm)
VIEWS = {
    "robot_front34": (base + 2.0 * fwd + 1.4 * left + 1.3 * up, base + 0.55 * up, 24),
    "robot_side":    (base + 3.0 * left + 0.8 * up, base + 0.55 * up, 30),
    "robot_rear34":  (base - 2.0 * fwd - 1.4 * left + 1.5 * up, base + 0.6 * up, 24),
    "chase":         (base - 4.0 * fwd + 2.2 * up, base + 10.0 * fwd, 18),
    "overview":      (np.array([-72.0, -72.0, 48.0]), np.array([0.0, 0.0, 0.0]), 18),  # 100 m world
}

# OAK-D close-ups around oak_rgb_camera_frame; the OAK's own view is rendered through its OakRGB camera below
oak = next((q for q in stage.Traverse(Usd.TraverseInstanceProxies())
            if q.GetName() == "oak_rgb_camera_frame"), None)
if oak is not None:
    m = UsdGeom.Xformable(oak).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    eye = np.array(m.ExtractTranslation())
    ax = np.array(m.TransformDir(Gf.Vec3d(1, 0, 0)))
    body = eye + np.array([0, 0, -0.02])  # body centre, just below the frame
    VIEWS["oak_closeup"] = (body + 0.45 * ax + 0.30 * np.cross(up, ax) + 0.15 * up, body, 35)
    VIEWS["oak_front"] = (body + 0.35 * ax + 0.02 * up, body, 40)
    VIEWS["oak_back"] = (body - 0.35 * ax + 0.12 * up, body, 40)
    print(f"[render] oak_rgb_camera_frame at {eye.round(3)}, looking {ax.round(2)}, "
          f"height above ground {eye[2]:.3f} m")
else:
    print("[render] oak_rgb_camera_frame not found")


def look_at(eye, target):
    """USD camera looks along its -Z with +Y up: build its world matrix."""
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Gf.Matrix4d(*x, 0, *y, 0, *z, 0, *eye, 1)


annots = {}
for name, (eye, target, focal) in VIEWS.items():
    path = f"/Render/{name}"
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0 * RES[1] / RES[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
    cam.AddTransformOp().Set(look_at(np.asarray(eye, float), np.asarray(target, float)))
    rprod = rep.create.render_product(path, RES)
    a = rep.AnnotatorRegistry.get_annotator("rgb")
    a.attach(rprod)
    annots[name] = a

# oak_pov: through the robot's own OakRGB camera at its own resolution (what ROS publishes)
oak_cam = next((q for q in stage.Traverse(Usd.TraverseInstanceProxies()) if q.GetName() == "OakRGB"), None)
if oak_cam is not None:
    w, h = oak_cam.GetCustomDataByKey("oak:resolution")
    a = rep.AnnotatorRegistry.get_annotator("rgb")
    a.attach(rep.create.render_product(str(oak_cam.GetPath()), (int(w), int(h))))
    annots["oak_pov"] = a
else:
    print("[render] OakRGB camera not found"); annots["oak_pov"] = None

# chase_pov: what the GUI viewport shows through the ChaseCam riding on the robot (run_sim.py starts on it)
chase = next((q for q in stage.Traverse(Usd.TraverseInstanceProxies()) if q.GetName() == "ChaseCam"), None)
if chase is not None:
    a = rep.AnnotatorRegistry.get_annotator("rgb")
    a.attach(rep.create.render_product(str(chase.GetPath()), RES))
    annots["chase_pov"] = a
else:
    print("[render] ChaseCam not found"); annots["chase_pov"] = None

for _ in range(WARMUP):
    app.update()
rep.orchestrator.step(rt_subframes=8)

OUT.mkdir(exist_ok=True)
bad = []
for name, a in annots.items():
    if a is None:
        bad.append(name); continue
    img = np.asarray(a.get_data())
    if img.ndim != 3 or img.size == 0:
        bad.append(name); print(f"[render] {name}: no data"); continue
    rgb = img[..., :3]
    Image.fromarray(rgb).save(OUT / f"{name}.png")
    print(f"[render] {OUT / (name + '.png')}  {rgb.shape[1]}x{rgb.shape[0]}  "
          f"mean {rgb.mean():.0f}  std {rgb.std():.0f}")
    if rgb.std() < 5:  # flat image = nothing rendered
        bad.append(name)

print("RESULT:", "ALL RENDERED" if not bad else f"BLANK/MISSING: {bad}")
sys.stdout.flush()
os._exit(0 if not bad else 1)
