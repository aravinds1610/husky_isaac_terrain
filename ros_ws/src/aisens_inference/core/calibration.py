"""
Camera / LiDAR / radar calibration shared by the model (projection prior) and predict.py.

All values come from config.py. CAM_K belongs to an image of CAM_K_IMAGE_SIZE and is scaled to
other sizes of the same view (same aspect ratio, no crop), e.g. the 224 x 224 model input.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from config import CAM_K, CAM_K_IMAGE_SIZE, T_LIDAR_TO_CAM, T_RADAR_TO_CAM, LIDAR_CAM_CORRECTIONS


def intrinsics_for(width, height):
    """CAM_K scaled to an image of width x height."""
    K = np.array(CAM_K, dtype=np.float64)
    K[0] *= width / CAM_K_IMAGE_SIZE[0]
    K[1] *= height / CAM_K_IMAGE_SIZE[1]
    return K


def lidar_to_cam(timestamp=None):
    """
    4x4 LiDAR -> camera transform for a frame recorded at `timestamp` (seconds, e.g. the first
    part of a frame name like 1765447352_659806268); None = the latest recording period.
    The period's correction from config is applied in the camera frame.
    """
    periods = sorted(LIDAR_CAM_CORRECTIONS, key=lambda p: p[0])
    _, rpy, t = periods[-1]
    if timestamp is not None:
        for start, p_rpy, p_t in periods:
            if start <= float(timestamp):
                rpy, t = p_rpy, p_t
    T = np.array(T_LIDAR_TO_CAM, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler('xyz', rpy, degrees=True).as_matrix() @ T[:3, :3]
    T[:3, 3] = T[:3, 3] + np.asarray(t)
    return T


def lidar_nominal_to_cam():
    """4x4 LiDAR -> camera transform of the nominal mounting (no per-period correction)."""
    return np.array(T_LIDAR_TO_CAM, dtype=np.float64)


def rectify_lidar(points, timestamp):
    """
    LiDAR points (N, >=3; xyz first) moved so that the nominal mounting maps them correctly:
    p' = T_nominal^-1 T_period p. Afterwards one fixed transform (lidar_nominal_to_cam) holds for
    every recording period. The correction is small (< 2 deg, < 6 cm), so the cloud barely changes.
    """
    M = np.linalg.inv(lidar_nominal_to_cam()) @ lidar_to_cam(timestamp)
    out = np.array(points, dtype=np.float64, copy=True)
    out[:, :3] = out[:, :3] @ M[:3, :3].T + M[:3, 3]
    return out.astype(points.dtype)


def augment_in_camera_frame(xyz, T, flip=False, angle_deg=0.0, fy_over_fx=1.0, flip_shift=0.0):
    """
    Applies the image's horizontal flip and rotation to points xyz (N, 3) in a sensor frame whose
    transform to the camera is T, so the points keep projecting onto the same image content:
    flip mirrors the camera x axis; angle_deg matches TF.rotate(img, angle_deg) (counter-clockwise
    on screen). The model input is squashed to a square, so its pixels are not square
    (fy_over_fx = fy / fx of that image): a rotation in pixels is then a sheared rotation of the
    camera-frame x / y. flip_shift = (W - 1 - 2 cx) / fx makes the mirror axis the image centre
    (where hflip mirrors) rather than the principal point. Rotation assumes cx, cy near the centre.
    """
    cam = xyz @ T[:3, :3].T + T[:3, 3]
    if flip:
        cam[:, 0] = -cam[:, 0] + flip_shift * cam[:, 2]
    if angle_deg:
        a = np.radians(angle_deg)
        x, y = cam[:, 0].copy(), cam[:, 1].copy()
        cam[:, 0] = np.cos(a) * x + fy_over_fx * np.sin(a) * y
        cam[:, 1] = -np.sin(a) * x / fy_over_fx + np.cos(a) * y
    Ti = np.linalg.inv(T)
    return cam @ Ti[:3, :3].T + Ti[:3, 3]


def radar_to_cam():
    """4x4 radar (base_link) -> camera transform."""
    return np.array(T_RADAR_TO_CAM, dtype=np.float64)


def project(points_xyz, T, K):
    """
    points_xyz: (N, 3) in the sensor frame.
    Returns uv (N, 2) pixel coordinates and depth (N,) along the camera axis
    (depth <= 0 means behind the camera).
    """
    cam = (T[:3, :3] @ points_xyz.T).T + T[:3, 3]
    depth = cam[:, 2]
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    uv = (K[:2, :2] @ (cam[:, :2] / safe[:, None]).T).T + K[:2, 2]
    return uv, depth
