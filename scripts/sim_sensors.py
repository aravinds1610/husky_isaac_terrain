"""Sim sensor constants shared by build_world.py and the tests (no Isaac imports).

OAK-D colour/depth camera, matched to model D's calibration (model_d/config_used.py): CAM_K belongs
to a 768x480 image (fx 456.87, fy 456.77), scaled here to the OAK-D LR's native 1280x800 (same view).
The principal point is left at the image centre: CAM_K's (632.1, 404.2) at 1280x800 is 7.9 / 4.2 px
off, under 1.5 px at the model's 224x224 input (one patch = 16 px).
"""
CAM_RES = (1280, 800)
CAM_FX = 456.86865 * CAM_RES[0] / 768   # 761.45 px -> HFOV 1.398 rad (80.1 deg)
CAM_H_APERTURE = 20.955  # mm (Isaac default); focal length follows from fx

# base_link height above flat ground with the robot at rest (sim_check.py, 2026-12-14: root z 0.136 m)
BASE_LINK_HEIGHT = 0.136


def cam_K():
    """3x3 intrinsics of the sim camera as Isaac's camera_info reports them (centred principal point)."""
    w, h = CAM_RES
    return [[CAM_FX, 0.0, w / 2], [0.0, CAM_FX, h / 2], [0.0, 0.0, 1.0]]

# ---- Real-robot sensor poses (husky-bot main, husky_description URDF; the report's robot description).
# base_link of the real robot is REAL_BASE_HEIGHT above ground. The sim places every sensor at the same
# height above ground and the same x/y relative to base_link (decision 2026-12-14: "URDF/report pose").
REAL_BASE_HEIGHT = 0.1323
REAL_CAM_XYZ = (-0.2688, -0.02, 0.725)      # oak_rgb_camera_frame in base_link
REAL_LIVOX_XYZ = (-0.2688, 0.0, 0.785)      # livox_frame in base_link (IMU 0.258 m behind centre: report 'about 0.27 m')
LIVOX_IMU_OFFSET = (0.011, 0.02329, -0.04412)  # livox_frame -> livox_imu_link, Livox factory value


def calib_pixel_error(T_body_to_cam, T_calib, ranges=(2.0, 6.0, 10.0, 20.0), K_calib=None, size=224):
    """Max pixel offset, at the model's size x size input, between LiDAR points projected with the sim's
    true body->camera transform and with the model's calibration, for points straight ahead and across the
    camera view at each range. Returns {range: px}. K_calib: 3x3 at the model input (default: CAM_K scaled)."""
    import numpy as np
    if K_calib is None:
        K_calib = np.array([[456.86865 * size / 768, 0, 379.27856 * size / 768],
                            [0, 456.77374 * size / 480, 242.52258 * size / 480], [0, 0, 1.0]])
    out = {}
    for r in ranges:
        # points in the camera optical frame at depth r across the view, moved into the body frame
        u = np.linspace(-0.8, 0.8, 9)
        cam = np.array([[x * r, y * r, r] for x in u for y in (-0.5, 0.0, 0.5)])
        body = (cam - T_body_to_cam[:3, 3]) @ T_body_to_cam[:3, :3]
        proj = []
        for T in (T_body_to_cam, T_calib):
            c = body @ T[:3, :3].T + T[:3, 3]
            proj.append((K_calib[:2, :2] @ (c[:, :2] / c[:, 2:]).T).T + K_calib[:2, 2])
        out[r] = float(np.linalg.norm(proj[0] - proj[1], axis=1).max())
    return out
