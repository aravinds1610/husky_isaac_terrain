"""Import robot/a300.urdf (Clearpath Husky A300) into USD, headless.

Run:  robot/gen_urdf.sh && ~/isaacsim/python.sh scripts/import_robot.py
Out:  robot/usd/<name>.usd   (path printed at the end)
"""
import os
import shutil
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.kit.app  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
    "isaacsim.asset.importer.urdf", True)

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
URDF = ROOT / "robot" / "a300.urdf"
OUT_DIR = ROOT / "robot" / "usd"

cfg = URDFImporterConfig(
    urdf_path=str(URDF),
    usd_path=str(OUT_DIR),
    fix_base=False,               # mobile robot: floating base
    merge_fixed_joints=False,     # keep every URDF frame (mounts, base_footprint) for TF/sensors
    collision_from_visuals=False, # use the URDF's own collision shapes
    allow_self_collision=False,
    joint_drive_type="force",
    joint_target_type="velocity", # wheels are driven by velocity targets
    override_joint_stiffness=0.0, # velocity drive: no position spring
    override_joint_damping=1.0e4, # starting value, tune in the control phase
)
# robot/usd/ holds only generated output; the importer does not overwrite an existing
# robot folder (it writes a300_1/ instead), so clear it to keep the path stable
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
out = URDFImporter(cfg).import_urdf()
print(f"[import] wrote {out}")
sys.stdout.flush()
os._exit(0 if out and os.path.exists(out) else 1)
