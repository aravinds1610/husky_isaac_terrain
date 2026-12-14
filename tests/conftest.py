"""Shared fixtures for the model D / architecture tests.

Run:  .venv/bin/python -m pytest tests -v
The venv has torch and sees the system ROS 2 Jazzy packages (--system-site-packages).
ROS_DOMAIN_ID is set to 77 so the node tests never talk to a running sim or robot stack.
"""
import importlib.util
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ["ROS_DOMAIN_ID"] = "77"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WS_SRC = ROOT / "ros_ws" / "src"
CORE = WS_SRC / "aisens_inference" / "core"
MODEL_DIR = ROOT / "model_d"
URDF = ROOT / "robot" / "a300.urdf"
NAV_PARAMS = WS_SRC / "husky_navigation" / "config" / "navigation_params.yaml"
SIM_PROJECTION_PARAMS = WS_SRC / "aisens_projection" / "config" / "oak_isaac.yaml"
WORLD = ROOT / "worlds" / "terrain.usd"
# Model D's weights are not public (git-ignored); tests that need them skip when they are absent.
WEIGHTS = [MODEL_DIR / "model.pth", MODEL_DIR / "memory_bank.pt"]
needs_weights = pytest.mark.skipif(not all(w.exists() for w in WEIGHTS),
                                   reason="model D weights (model_d/model.pth, memory_bank.pt) not present")

for p in (WS_SRC / "aisens_inference", WS_SRC / "aisens_projection", ROOT / "scripts"):
    sys.path.insert(0, str(p))

# Values stated in the report (AT_Husky_Project_Report.pdf) for network D
REPORT = {
    "val_iou": 0.883,          # Table C.1, network D, validation IoU
    "params_total_M": 53.1,    # Section 4.4.1
    "params_trained_M": 44.5,  # Section 4.4.1
}


@pytest.fixture(scope="session")
def cfg():
    """model_d/config_used.py, the run's own config (as fusion_node loads it)."""
    spec = importlib.util.spec_from_file_location("config_used_for_tests", MODEL_DIR / "config_used.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _joints():
    root = ET.parse(URDF).getroot()
    return {j.find("child").get("link"): (j.find("parent").get("link"), j.find("origin"))
            for j in root.findall("joint")}


def _origin(o):
    m = np.eye(4)
    if o is None:
        return m
    m[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix()
    m[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return m


@pytest.fixture(scope="session")
def fk():
    """fk(link) -> 4x4 pose of the link in base_link, from robot/a300.urdf (what Isaac imports)."""
    joints = _joints()

    def pose(link):
        m = np.eye(4)
        while link in joints:
            parent, origin = joints[link]
            m = _origin(origin) @ m
            link = parent
        assert link == "base_link", f"chain ends at {link}"
        return m
    return pose


@pytest.fixture(scope="session")
def aisens():
    """The model code exactly as fusion_node imports it: (cfg, torch, calibration, make_lidar, make_radar, Model)."""
    from aisens_inference.fusion_node import load_aisens
    return load_aisens(str(CORE), str(MODEL_DIR))


@pytest.fixture(scope="session")
def ckpt(aisens):
    if not all(w.exists() for w in WEIGHTS):
        pytest.skip("model D weights (model_d/model.pth, memory_bank.pt) not present")
    torch = aisens[1]
    return torch.load(MODEL_DIR / "model.pth", map_location="cpu", weights_only=True)


@pytest.fixture(scope="session")
def model_d(aisens, ckpt):
    """Network D on the GPU if there is one, built and loaded as fusion_node does (strict load)."""
    _, torch, _, _, _, SegmentationModel = aisens
    model = SegmentationModel(lidar=True, radar=True, point_stats=ckpt.get("point_stats"))
    model.load_state_dict(ckpt["model_state_dict"])
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return model.to(dev).eval(), dev
