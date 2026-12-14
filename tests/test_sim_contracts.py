"""The Isaac sim against the interfaces of the report's architecture (Figure 4.2, Table B.1, Appendix A).

Each test states the contract it checks. No model weights are run here; see test_model_d.py.
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import NAV_PARAMS, SIM_PROJECTION_PARAMS, WORLD
from conftest import WS_SRC
from sim_sensors import (BASE_LINK_HEIGHT, CAM_RES, LIVOX_IMU_OFFSET, REAL_BASE_HEIGHT, REAL_CAM_XYZ,
                         REAL_LIVOX_XYZ, cam_K, calib_pixel_error)

REAL_CAMERA_HEIGHT = REAL_BASE_HEIGHT + REAL_CAM_XYZ[2]  # 0.857 m
FUSION_PARAMS = WS_SRC / "husky_isaac_bridge" / "config" / "fusion_isaac.yaml"


def body_to_cam(fk):
    return np.linalg.inv(fk("oak_rgb_camera_optical_frame")) @ fk("livox_imu_link")


def scaled_calib_K(cfg, w, h):
    K = np.array(cfg.CAM_K, float)
    K[0] *= w / cfg.CAM_K_IMAGE_SIZE[0]
    K[1] *= h / cfg.CAM_K_IMAGE_SIZE[1]
    return K


# ---------------------------------------------------------------- calibration (projection prior, Eq. 4.3)
@pytest.mark.parametrize("link,real", [
    ("livox_frame", REAL_LIVOX_XYZ),
    ("livox_imu_link", tuple(np.add(REAL_LIVOX_XYZ, LIVOX_IMU_OFFSET))),
    ("oak_rgb_camera_frame", REAL_CAM_XYZ),
])
def test_sensors_at_real_urdf_pose(fk, link, real):
    """Decision 2026-12-14: every sensor at the real robot's (report's) height above ground and x/y."""
    p = fk(link)[:3, 3]
    want = np.array([real[0], real[1], real[2] + REAL_BASE_HEIGHT - BASE_LINK_HEIGHT])
    assert np.abs(p - want).max() < 1e-4, f"{link} at {p.round(4)}, real pose {want.round(4)}"


def test_fusion_params_carry_the_sim_lidar_to_camera(fk):
    """fusion_node's lidar_to_cam (config/fusion_isaac.yaml) must be the sim URDF's body -> camera."""
    p = yaml.safe_load(FUSION_PARAMS.read_text())["aisens_fusion_node"]["ros__parameters"]
    T = np.array(p["lidar_to_cam"], float).reshape(4, 4)
    assert np.abs(T - body_to_cam(fk)).max() < 1e-5
    assert p["rectify_lidar"] is False and p["use_radar"] is False


def test_lidar_correction_makes_projections_exact(cfg, fk):
    """Without correction the URDF pose projects LiDAR points off by up to one patch at 2 m; moved into the
    nominal mounting (fusion_node lidar_to_cam), they project exactly as the sim's true geometry."""
    T_nom, T_sim = np.array(cfg.T_LIDAR_TO_CAM, float), body_to_cam(fk)
    raw = calib_pixel_error(T_sim, T_nom)
    print("\n[calib] uncorrected error at 224 px by range:", {k: round(v, 1) for k, v in raw.items()})
    assert raw[2.0] < 16, "uncorrected error exceeds one patch at 2 m"
    fix = np.linalg.inv(T_nom) @ T_sim           # what fusion_node applies to each point
    fixed = calib_pixel_error(T_sim, T_nom @ fix)  # the model projects corrected points with T_nom
    assert max(fixed.values()) < 1e-6, fixed


def test_camera_aspect_matches_calibration(cfg):
    """fusion_node squashes the image to 224x224 and warns when the aspect differs from CAM_K's by > 0.02."""
    sim, calib = CAM_RES[0] / CAM_RES[1], cfg.CAM_K_IMAGE_SIZE[0] / cfg.CAM_K_IMAGE_SIZE[1]
    assert abs(sim - calib) < 1e-9, f"sim {sim:.4f} vs calibration {calib:.4f}"


def test_camera_focal_length_matches_calibration(cfg):
    K_sim, K_cal = np.array(cam_K()), scaled_calib_K(cfg, *CAM_RES)
    for i, name in ((0, "fx"), (1, "fy")):
        rel = abs(K_sim[i, i] - K_cal[i, i]) / K_cal[i, i]
        assert rel < 1e-3, f"{name}: sim {K_sim[i, i]:.2f} vs calibration {K_cal[i, i]:.2f}"


def test_projection_error_at_model_input_is_subpixel_scale(cfg):
    """Points projected with the sim camera vs the training calibration, at the model's 224x224 input.
    The only difference is the centred principal point; it must stay far below one 16 px patch."""
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-8, 8, 500), rng.uniform(-1, 2, 500), rng.uniform(2, 30, 500)]  # camera frame
    errs = []
    for K in (np.array(cam_K()), scaled_calib_K(cfg, *CAM_RES)):
        K224 = K.copy()
        K224[0] *= 224 / CAM_RES[0]
        K224[1] *= 224 / CAM_RES[1]
        errs.append((K224[:2, :2] @ (pts[:, :2] / pts[:, 2:]).T).T + K224[:2, 2])
    d = np.linalg.norm(errs[0] - errs[1], axis=1).max()
    assert d < 2.0, f"max offset {d:.2f} px at 224x224 (one patch = 16 px)"


def test_camera_height_matches_real_robot(fk):
    """The model learned the floor's look from the real camera height; the sim camera must sit there too."""
    h = fk("oak_rgb_camera_optical_frame")[2, 3] + BASE_LINK_HEIGHT
    assert abs(h - REAL_CAMERA_HEIGHT) < 0.005, f"sim {h:.3f} m vs real {REAL_CAMERA_HEIGHT:.3f} m"


# ---------------------------------------------------------------- semantic projection (Section 4.2.6)
def flat_ground_depth(fk):
    """32FC1 depth (metres along the optical axis) of flat ground as Isaac renders it; sky = +inf."""
    w, h = CAM_RES
    K = np.array(cam_K())
    T = fk("oak_rgb_camera_optical_frame")  # optical -> base_link
    u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)  # z = 1
    dir_b = rays @ T[:3, :3].T
    ground_z = -BASE_LINK_HEIGHT
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (ground_z - T[2, 3]) / dir_b[..., 2]  # optical-axis depth, since rays have z = 1
    return np.where((dir_b[..., 2] < 0) & (s > 0), s, np.inf).astype(np.float32)


def test_sim_projection_config():
    p = yaml.safe_load(SIM_PROJECTION_PARAMS.read_text())["semantic_projection"]["ros__parameters"]
    assert p["depth_scale"] == 1.0, "Isaac depth is 32FC1 metres"
    assert p["depth_topic"] == "/oak/stereo/image_raw"
    assert p["camera_info_topic"] == "/oak/rgb/camera_info"
    assert p["mask_semantics"] == "free" and p["mask_threshold"] == 127


def test_projection_puts_sim_ground_on_the_ground(fk):
    """Mask + Isaac depth -> points in base_link: drivable ground must land at ground height
    (report: 96-98 % of drivable points within 10 cm of the ground plane on real data)."""
    from aisens_projection.projection import backproject, split_mask
    p = yaml.safe_load(SIM_PROJECTION_PARAMS.read_text())["semantic_projection"]["ros__parameters"]
    depth = flat_ground_depth(fk)
    mask = np.full(depth.shape, 255, np.uint8)  # everything "drivable"
    drivable, _ = split_mask(mask, p["mask_threshold"], p["mask_semantics"])
    pts = backproject(drivable.astype(np.uint8), depth, np.array(cam_K()), depth_scale=p["depth_scale"],
                      min_range=p["min_range"], max_range=p["max_range"], stride=p["stride"])
    T = fk("oak_rgb_camera_optical_frame")
    base = pts @ T[:3, :3].T + T[:3, 3]
    assert len(base) > 1000, f"only {len(base)} points"
    assert np.isfinite(base).all(), "sky (inf depth) leaked into the cloud"
    err = np.abs(base[:, 2] + BASE_LINK_HEIGHT).max()
    assert err < 1e-3, f"ground points off the ground by up to {err * 100:.2f} cm"
    assert base[:, 0].min() > 0, "ground points behind the robot"


def semantic_layers():
    params = yaml.safe_load(NAV_PARAMS.read_text())
    out = {}
    for costmap in ("local_costmap", "global_costmap"):
        layer = params[costmap][costmap]["ros__parameters"]["semantic_layer"]
        out[costmap] = layer
    return out


@pytest.mark.parametrize("costmap", ["local_costmap", "global_costmap"])
def test_flat_ground_is_inside_the_semantic_height_gate(costmap):
    """semantic_layer only accepts points between min/max_obstacle_height (report: -0.6..0.2 m,
    'the ground lies about 0.13 m below base_link'). The sim's ground must be inside that window."""
    layer = semantic_layers()[costmap]
    lo, hi = layer["min_obstacle_height"], layer["max_obstacle_height"]
    assert lo < -BASE_LINK_HEIGHT < hi, f"ground {-BASE_LINK_HEIGHT} m outside [{lo}, {hi}]"


def test_terrain_curvature_vs_semantic_height_gate():
    """The planar EKF (two_d_mode) keeps base_link level, so a constant slope looks flat; only the change
    of slope within the 4 m marking range moves ground points in height. Over the hills of this world,
    ground points must stay inside the gate for the semantic layer to work everywhere."""
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    # compose only the terrain prim: the full stage would try to fetch the NVIDIA tree/rock assets over https
    stage = Usd.Stage.OpenMasked(str(WORLD), Usd.StagePopulationMask(["/World/Terrain"]))
    pts = np.array(UsdGeom.Mesh(stage.GetPrimAtPath("/World/Terrain")).GetPointsAttr().Get())
    xs, ys = np.unique(pts[:, 0].round(4)), np.unique(pts[:, 1].round(4))
    n, res = len(xs), xs[1] - xs[0]
    H = np.full((len(ys), n), np.nan)
    H[np.round((pts[:, 1] - ys[0]) / res).astype(int), np.round((pts[:, 0] - xs[0]) / res).astype(int)] = pts[:, 2]
    assert not np.isnan(H).any(), "terrain is not a regular grid"
    gy, gx = np.gradient(H, res)
    lo, hi = semantic_layers()["local_costmap"]["min_obstacle_height"], semantic_layers()["local_costmap"]["max_obstacle_height"]
    mark_range = 4.0

    def height(x, y):
        i = np.clip(np.round((y - ys[0]) / res).astype(int), 0, n - 1)
        j = np.clip(np.round((x - xs[0]) / res).astype(int), 0, n - 1)
        return H[i, j], gx[i, j], gy[i, j]

    rng = np.random.default_rng(1)
    inside = total = 0
    worst = 0.0
    for _ in range(400):  # random robot poses away from the edges
        x0, y0, yaw = rng.uniform(-45, 45), rng.uniform(-45, 45), rng.uniform(0, 2 * np.pi)
        h0, sx, sy = height(np.array(x0), np.array(y0))
        r = rng.uniform(1.6, mark_range, 50)            # camera sees ground from ~1.6 m
        a = yaw + rng.uniform(-0.70, 0.70, 50)           # within the 80 deg HFOV
        px, py = x0 + r * np.cos(a), y0 + r * np.sin(a)
        hp, _, _ = height(px, py)
        rel = hp - (h0 + sx * (px - x0) + sy * (py - y0)) - BASE_LINK_HEIGHT  # height in base_link
        ok = (rel > lo) & (rel < hi)
        inside += ok.sum()
        total += ok.size
        worst = max(worst, np.abs(rel + BASE_LINK_HEIGHT).max())
    frac = inside / total
    print(f"\n[terrain] {100 * frac:.1f} % of ground points within 4 m inside [{lo}, {hi}] m; "
          f"worst deviation from the robot's plane {worst:.2f} m")
    assert frac > 0.99, f"only {100 * frac:.1f} % of ground points pass the semantic height gate"


def test_base_footprint_on_the_ground():
    """base_footprint must be the ground point under base_link (husky_description, pointcloud_to_laserscan's slice):
    z = wheel centre - wheel radius. Clearpath's macro put it 0.30 m above the ground (fixed in gen_urdf.sh)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(Path(__file__).resolve().parent.parent / "robot" / "a300.urdf").getroot()
    J = {j.find("child").get("link"): (j.find("parent").get("link"), j.find("origin")) for j in root.findall("joint")}

    def z_in_base(link):
        z = 0.0
        while link != "base_link":
            parent, o = J[link]
            z += float(((o.get("xyz") if o is not None else None) or "0 0 0").split()[2])
            link = parent
        return z
    radius = 0.1651
    for wheel in ("front_left_wheel_link", "rear_right_wheel_link"):
        assert abs(z_in_base("base_footprint") - (z_in_base(wheel) - radius)) < 1e-3
