"""Pinhole back-projection of a segmentation mask into a metric point cloud.

Deliberately pure-numpy and ROS-free so it can be unit-tested offline against
recorded frames before anything is wired to the robot. The ROS node in
projection_node.py is a thin wrapper around backproject().

Math is the standard pinhole inverse, same as New_fusion/camera_3D_projection.py
on branch feature/data_pipeline:

    x = (u - cx) * Z / fx
    y = (v - cy) * Z / fy
    z = Z

Output is in the CAMERA OPTICAL frame (REP-103: z forward, x right, y down).
Converting to base_link/odom is tf2's job, not ours -- that is the one part of
the offline script that does not survive contact with a moving robot.
"""
import numpy as np


def backproject(mask, depth, K, depth_scale=0.001,
                min_range=0.3, max_range=10.0, stride=1):
    """mask, depth -> (N,3) float32 points in the camera optical frame.

    mask        (H,W) -- any nonzero pixel is taken as belonging to the class
    depth       (H,W) -- raw depth, multiplied by depth_scale to get metres
                         (uint16 millimetres is the usual case -> 0.001)
    K           (3,3) -- camera intrinsics, straight from CameraInfo.k
    min/max_range      -- metres. max_range matters: at 480x768 a pixel subtends
                          ~1 cm at 5 m but ~3 cm at 15 m, coarser than a 5 cm
                          costmap cell, so far returns are just noise. Clamp it.
    stride             -- take every Nth masked pixel. A 37%-covered 480x768
                          mask is ~138k points; at 10 Hz that will bury the
                          costmap. stride=4 keeps ~8.6k.
    """
    if mask.shape != depth.shape:
        raise ValueError(f"mask {mask.shape} and depth {depth.shape} differ")

    valid = mask > 0
    if stride > 1:
        keep = np.zeros_like(valid)
        keep[::stride, ::stride] = True
        valid &= keep

    v_idx, u_idx = np.nonzero(valid)
    if v_idx.size == 0:
        return np.empty((0, 3), np.float32)

    z = depth[v_idx, u_idx].astype(np.float32) * depth_scale

    # Zero depth means the sensor returned nothing for that pixel. Keeping it
    # would place the point at the camera origin, i.e. a phantom obstacle
    # directly under the robot -- which the costmap would happily inflate.
    good = (z > min_range) & (z < max_range)
    if not good.any():
        return np.empty((0, 3), np.float32)
    u_idx, v_idx, z = u_idx[good], v_idx[good], z[good]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (u_idx - cx) * z / fx
    y = (v_idx - cy) * z / fy
    return np.stack((x, y, z), axis=-1).astype(np.float32)


def split_mask(mask, threshold=127, semantics='free'):
    """Segmentation mask -> (drivable, non_drivable) boolean images.

    semantics='free'      masked pixels are drivable ground (the AISENS model)
    semantics='obstacle'  masked pixels are NOT drivable; everything else is

    The two outputs are exact complements. Whether a pixel then becomes a point
    is up to backproject(): pixels without valid depth (sky, out of range) drop
    out of both clouds.
    """
    if semantics not in ('free', 'obstacle'):
        raise ValueError(f"semantics must be 'free' or 'obstacle', got '{semantics}'")
    hit = np.asarray(mask) > threshold
    return (hit, ~hit) if semantics == 'free' else (~hit, hit)
