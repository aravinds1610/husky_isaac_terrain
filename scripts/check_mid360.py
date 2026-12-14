"""Validate the MID-360 stand-in profile with NVIDIA's sensor_checker (parameters + firing schedule).
The unmodified Velodyne template is checked too, as a control that the checker itself works.

Run:  ~/isaacsim/python.sh scripts/check_mid360.py      (exit 0 = valid)
"""
import os
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402

app_utils.enable_extension("isaacsim.sensors.experimental.rtx")
app.update()
import isaacsim.sensors.experimental.rtx.sensor_checker as sc  # noqa: E402  (Isaac's copy of NVIDIA's checker)

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path.home() / "isaacsim/extscache/omni.sensors.nv.lidar-3.4.0+187cf21b.lx64.r.cp312/docs/assets/Velodyne_Alpha_Prime_Rev4.usda"
ASSETS = [(TEMPLATE, "/Velodyne_Alpha_Prime_Rev4", "control"),
          (ROOT / "robot/sensors/Livox_Mid360_approx.usda", "/Livox_Mid360_approx", "MID-360 stand-in")]
ok = True
for path, prim, label in ASSETS:
    model = sc.ModelInfo()
    model.modelName, model.modelVersion, model.schemaVersion, model.modelVendor = "lidar.core", "1.0", "1.0", "nv"
    checker = sc.SensorCheckerUtil()
    err = checker.init(model) or checker.validateParams(str(path), prim)
    # Isaac 6.2's copy of the checker has no getSchedulerInfo (schedule check); params only then
    sched = checker.getSchedulerInfo().errorString if not err and hasattr(checker, "getSchedulerInfo") else None
    good = not err and not sched
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] {label}: {path.name}" + (f"  params: {err}" if err else "")
          + (f"  schedule: {sched}" if sched else ""))
print("RESULT:", "ALL PASS" if ok else "FAILURES")
sys.stdout.flush()
os._exit(0 if ok else 1)
