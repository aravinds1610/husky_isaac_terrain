"""Network D (model_d/) as the report describes it, and its inputs as the sim will produce them."""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import REPORT, ROOT
from sim_sensors import BASE_LINK_HEIGHT, CAM_RES, cam_K

SIM_FRAME = ROOT / "renders" / "oak_pov.png"  # a real 1280x800 frame of the sim's OAK camera


# ---------------------------------------------------------------- the checkpoint is network D
def test_checkpoint_is_network_d(ckpt, cfg):
    assert cfg.USE_PROJECTION_PRIOR is True, "network D uses the projection prior (C and D, Table 4.4)"
    assert abs(ckpt["val_iou"] - REPORT["val_iou"]) < 0.0005, f"val IoU {ckpt['val_iou']:.4f}"


def test_parameter_counts_match_report(model_d):
    model, _ = model_d
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    assert abs(total - REPORT["params_total_M"]) < 0.05, f"{total:.2f} M parameters"
    assert abs(trained - REPORT["params_trained_M"]) < 0.05, f"{trained:.2f} M trained"


def test_trained_calibration_equals_sim(ckpt, cfg, fk):
    """The projection prior's calibration is saved in the checkpoint (buffers T_lidar, K_input). With
    fusion_node's lidar_to_cam correction (config/fusion_isaac.yaml) the sim's corrected LiDAR geometry
    must equal T_lidar, and the sim camera (at 224x224) must equal K_input."""
    import yaml
    from conftest import WS_SRC
    sd = ckpt["model_state_dict"]
    T_trained, K_trained = sd["T_lidar"].numpy(), sd["K_input"].numpy()
    assert np.abs(T_trained - np.array(cfg.T_LIDAR_TO_CAM)).max() < 1e-6, "checkpoint and config disagree"
    p = yaml.safe_load((WS_SRC / "husky_isaac_bridge/config/fusion_isaac.yaml").read_text())
    T_param = np.array(p["aisens_fusion_node"]["ros__parameters"]["lidar_to_cam"], float).reshape(4, 4)
    T_sim = np.linalg.inv(fk("oak_rgb_camera_optical_frame")) @ fk("livox_imu_link")
    fix = np.linalg.inv(T_trained) @ T_param      # fusion_node: inv(T_nominal) @ lidar_to_cam
    assert np.abs(T_trained @ fix - T_sim).max() < 1e-5, "corrected points do not project as the sim geometry"
    K_sim = np.array(cam_K())
    K_sim[0] *= 224 / CAM_RES[0]
    K_sim[1] *= 224 / CAM_RES[1]
    assert abs(K_sim[0, 0] - K_trained[0, 0]) / K_trained[0, 0] < 1e-3
    assert abs(K_sim[1, 1] - K_trained[1, 1]) / K_trained[1, 1] < 1e-3
    pp = np.abs(K_sim[:2, 2] - K_trained[:2, 2]).max()
    assert pp < 1.5, f"principal point {pp:.2f} px off at 224x224"


# ---------------------------------------------------------------- inputs as the sim will produce them
def imu_height(fk):
    return fk("livox_imu_link")[2, 3] + BASE_LINK_HEIGHT


def synthetic_body_cloud(fk, seed=0):
    """FAST-LIO /cloud_registered_body-like points (x y z intensity normal_xyz curvature) in the IMU frame:
    flat ground from 8 m (a MID-360 at 1 m height sees the ground from about 8 m at -7 deg) and a wall."""
    rng = np.random.default_rng(seed)
    gz = -imu_height(fk)
    gx = rng.uniform(8, 25, 3000)
    ground = np.c_[gx, rng.uniform(-1, 1, 3000) * gx * np.tan(np.radians(40)), np.full(3000, gz),
                   rng.uniform(5, 40, 3000)]
    wall = np.c_[np.full(1500, 12.0), rng.uniform(-3, 3, 1500), rng.uniform(gz, 1.0, 1500),
                 rng.uniform(40, 120, 1500)]
    pts = np.r_[ground, wall].astype(np.float32)
    return np.c_[pts, np.zeros((len(pts), 4), np.float32)]


def radar_input(cfg):
    """Model radar input (5 x RADAR_PTS: x y z rcs v_rad in base_link), detections on the wall."""
    rad = np.zeros((5, cfg.RADAR_PTS), np.float32)
    k = 20
    rad[0, :k] = 11.7
    rad[1, :k] = np.linspace(-2, 2, k)
    rad[2, :k] = np.linspace(0.0, 1.5, k)
    rad[3, :k] = 10.0
    return rad


def preprocess(aisens, bgr):
    """fusion_node.preprocess_image, run on a stand-in node."""
    from aisens_inference.fusion_node import FusionNode
    cfg, torch = aisens[0], aisens[1]
    fake = SimpleNamespace(
        aspect_warned=False, calib_aspect=cfg.CAM_K_IMAGE_SIZE[0] / cfg.CAM_K_IMAGE_SIZE[1], cfg=cfg,
        W=cfg.INPUT_IMAGE_WIDTH, H=cfg.INPUT_IMAGE_HEIGHT, torch=torch,
        mean=np.array([0.485, 0.456, 0.406], np.float32), std=np.array([0.229, 0.224, 0.225], np.float32),
        get_logger=lambda: SimpleNamespace(warn=lambda *a, **k: pytest.fail(f"aspect warning: {a}")))
    return FusionNode.preprocess_image(fake, bgr)


@pytest.fixture(scope="module")
def inputs(aisens, fk):
    import cv2
    cfg, torch, _, make_lidar, _, _ = aisens
    bgr = cv2.imread(str(SIM_FRAME))
    assert bgr is not None and bgr.shape[:2] == (CAM_RES[1], CAM_RES[0]), f"{SIM_FRAME} missing or wrong size"
    lid = make_lidar(synthetic_body_cloud(fk), num_points=cfg.LIDAR_PTS)
    return {
        "image": preprocess(aisens, bgr),
        "black": preprocess(aisens, np.zeros_like(bgr)),
        "lidar": torch.from_numpy(lid)[None],
        "no_lidar": torch.zeros(1, 4, cfg.LIDAR_PTS),
        "radar": torch.from_numpy(radar_input(cfg))[None],
        "no_radar": torch.zeros(1, 5, cfg.RADAR_PTS),
        "n_lidar_real": int((lid[:3] != 0).any(0).sum()),
    }


def run(aisens, model_d, img, lid, rad):
    torch = aisens[1]
    model, dev = model_d
    with torch.no_grad():
        logits = model(img.to(dev), lidar=lid.to(dev), radar=rad.to(dev))
    return torch.sigmoid(logits).float().cpu().numpy()


CONDITIONS = {  # the report's test conditions (Section 4.4.5) plus "no sensor at all" (Outlook)
    "all_sensors": ("image", "lidar", "radar"),
    "camera_off": ("black", "lidar", "radar"),
    "lidar_only": ("black", "lidar", "no_radar"),
    "radar_only": ("black", "no_lidar", "radar"),
    "camera_only": ("image", "no_lidar", "no_radar"),
    "nothing": ("black", "no_lidar", "no_radar"),
}


def test_synthetic_lidar_survives_preprocessing(inputs):
    assert inputs["n_lidar_real"] > 1000, f"only {inputs['n_lidar_real']} LiDAR points in the camera FOV"


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_forward_every_sensor_combination(aisens, model_d, inputs, condition):
    img, lid, rad = (inputs[k] for k in CONDITIONS[condition])
    prob = run(aisens, model_d, img, lid, rad)
    assert prob.shape == (1, 1, 224, 224)
    assert np.isfinite(prob).all(), "non-finite output"
    floor = (prob[0, 0] > 0.5)
    rows = floor.mean(1)
    print(f"\n[{condition}] floor {100 * floor.mean():.1f} %, top-third floor {100 * rows[:75].mean():.1f} %, "
          f"bottom-third floor {100 * rows[150:].mean():.1f} %")
    # overlay for a visual check: renders/model_d_<condition>.png (green = predicted floor, as fusion_node)
    import cv2
    bgr = cv2.imread(str(SIM_FRAME)) if img is inputs["image"] else np.zeros((CAM_RES[1], CAM_RES[0], 3), np.uint8)
    full = cv2.resize(prob[0, 0], CAM_RES, interpolation=cv2.INTER_LINEAR) > 0.5
    bgr[full] = (0.5 * bgr[full] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
    cv2.imwrite(str(ROOT / "renders" / f"model_d_{condition}.png"), bgr)


def test_lidar_drives_the_mask_with_camera_off(aisens, model_d, inputs):
    """Camera off: the mask must depend on the LiDAR points (report: camera off IoU 0.762, from the points)."""
    with_pts = run(aisens, model_d, inputs["black"], inputs["lidar"], inputs["no_radar"])
    without = run(aisens, model_d, inputs["black"], inputs["no_lidar"], inputs["no_radar"])
    diff = np.abs(with_pts - without).mean()
    assert diff > 0.01, f"mean probability change {diff:.4f}: LiDAR has no effect"


def test_gpu_memory_and_latency(aisens, model_d, inputs):
    """Fits next to Isaac on the 8 GB GPU. Budget 1.5 GB of torch allocations (my limit, not a spec)."""
    torch = aisens[1]
    model, dev = model_d
    if dev.type != "cuda":
        pytest.skip("no CUDA")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    run(aisens, model_d, inputs["image"], inputs["lidar"], inputs["radar"])
    t0 = time.time()
    for _ in range(10):
        run(aisens, model_d, inputs["image"], inputs["lidar"], inputs["radar"])
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 10 * 1000
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n[gpu] peak allocated {peak:.2f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB, "
          f"{ms:.0f} ms per frame")
    assert peak < 1.5
