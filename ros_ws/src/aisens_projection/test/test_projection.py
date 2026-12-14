"""Unit tests for the pure-numpy back-projection.

These run offline with no ROS, no camera and no robot -- which is the whole
reason backproject() was kept ROS-free. Run with:

    python3 -m pytest src/aisens_projection/test/test_projection.py -v
"""
import numpy as np
import pytest

from aisens_projection.projection import backproject, split_mask


# Nominal 640x480 pinhole. fx == fy so x and y scale identically, which makes
# the expected values readable by hand.
FX, FY, CX, CY = 500.0, 500.0, 320.0, 240.0
K = np.array([[FX, 0.0, CX],
              [0.0, FY, CY],
              [0.0, 0.0, 1.0]])
H, W = 480, 640


def blank(fill=0, dtype=np.uint16):
    return np.full((H, W), fill, dtype)


def one_pixel(u, v, depth_raw):
    """Mask+depth with exactly one masked pixel at (u, v)."""
    mask = blank(0, np.uint8)
    depth = blank(0, np.uint16)
    mask[v, u] = 255
    depth[v, u] = depth_raw
    return mask, depth


# --- geometry -------------------------------------------------------------

def test_principal_point_maps_to_optical_axis():
    """A pixel at (cx, cy) sits dead ahead: x == y == 0, z == depth."""
    mask, depth = one_pixel(int(CX), int(CY), 1000)      # 1000 mm
    pts = backproject(mask, depth, K)

    assert pts.shape == (1, 3)
    np.testing.assert_allclose(pts[0], [0.0, 0.0, 1.0], atol=1e-6)


def test_offset_pixel_follows_pinhole_inverse():
    """x = (u-cx)*Z/fx, y = (v-cy)*Z/fy -- checked at a hand-computed pixel."""
    u, v, z = int(CX) + 100, int(CY) + 50, 2.0
    mask, depth = one_pixel(u, v, 2000)                  # 2000 mm -> 2.0 m
    pts = backproject(mask, depth, K)

    np.testing.assert_allclose(
        pts[0], [100 * z / FX, 50 * z / FY, z], atol=1e-6)   # [0.4, 0.2, 2.0]


def test_optical_frame_sign_convention():
    """REP-103 optical frame: +x right, +y DOWN. A pixel above the principal
    point must come back with negative y, not positive."""
    above, right = int(CY) - 60, int(CX) + 60
    mask, depth = one_pixel(right, above, 1500)
    pts = backproject(mask, depth, K)

    assert pts[0, 0] > 0, "pixel right of cx must give +x"
    assert pts[0, 1] < 0, "pixel above cy must give -y (y is down)"


def test_depth_scale_is_applied():
    """32FC1 metres (scale 1.0) and uint16 mm (scale 0.001) agree."""
    mask, depth_mm = one_pixel(int(CX), int(CY), 3000)
    depth_m = depth_mm.astype(np.float32) * 0.001

    mm = backproject(mask, depth_mm, K, depth_scale=0.001)
    metres = backproject(mask, depth_m, K, depth_scale=1.0)

    np.testing.assert_allclose(mm, metres, atol=1e-6)
    assert mm[0, 2] == pytest.approx(3.0)


# --- range gating ---------------------------------------------------------

def test_zero_depth_is_dropped_not_placed_at_origin():
    """The phantom-obstacle case: an unmasked-but-zero depth pixel would
    otherwise land at the camera origin, i.e. under the robot."""
    mask = blank(0, np.uint8)
    depth = blank(0, np.uint16)
    mask[240, 320] = 255            # masked, but depth stays 0

    pts = backproject(mask, depth, K)
    assert pts.shape == (0, 3)


def test_range_bounds_are_exclusive():
    """z must be strictly inside (min_range, max_range)."""
    mask = blank(0, np.uint8)
    depth = blank(0, np.uint16)
    for i, mm in enumerate([200, 300, 5000, 8000, 12000]):   # m: .2 .3 5 8 12
        mask[100, i] = 255
        depth[100, i] = mm

    pts = backproject(mask, depth, K, min_range=0.3, max_range=8.0)

    # 0.2 too near, 0.3 not > min, 8.0 not < max, 12.0 too far -> only 5.0 left
    assert pts.shape == (1, 3)
    assert pts[0, 2] == pytest.approx(5.0)


def test_everything_out_of_range_returns_empty():
    mask, depth = one_pixel(320, 240, 50000)     # 50 m
    pts = backproject(mask, depth, K, max_range=8.0)
    assert pts.shape == (0, 3)


# --- mask handling --------------------------------------------------------

def test_empty_mask_returns_empty_not_none():
    """Node code does `if pts.shape[0] == 0` -- this must never be None."""
    pts = backproject(blank(0, np.uint8), blank(1000), K)
    assert isinstance(pts, np.ndarray)
    assert pts.shape == (0, 3)


def test_any_nonzero_pixel_counts_as_masked():
    """Docstring promises `mask > 0`, so a faint 1 is as good as a 255."""
    mask = blank(0, np.uint8)
    depth = blank(1000)
    mask[10, 10] = 1
    mask[20, 20] = 255

    assert backproject(mask, depth, K).shape == (2, 3)


def test_boolean_mask_accepted():
    """The node passes `mask > threshold`, i.e. a bool array, not uint8."""
    mask = np.zeros((H, W), bool)
    depth = blank(1000)
    mask[240, 320] = True

    pts = backproject(mask, depth, K)
    np.testing.assert_allclose(pts[0], [0.0, 0.0, 1.0], atol=1e-6)


def test_unmasked_pixels_are_ignored():
    """A fully-valid depth image contributes nothing where the mask is 0."""
    mask = blank(0, np.uint8)
    mask[240, 320] = 255
    pts = backproject(mask, blank(1000), K)      # depth valid everywhere
    assert pts.shape == (1, 3)


# --- stride ---------------------------------------------------------------

def test_stride_subsamples_on_the_even_grid():
    """stride=N keeps pixels on the (::N, ::N) lattice only."""
    mask = blank(255, np.uint8)                  # everything masked
    depth = blank(1000)

    full = backproject(mask, depth, K, stride=1)
    every_4th = backproject(mask, depth, K, stride=4)

    assert full.shape[0] == H * W
    assert every_4th.shape[0] == (H // 4) * (W // 4)     # 120 * 160 = 19200


def test_stride_can_drop_the_only_masked_pixel():
    """Documenting real behaviour: stride is a fixed lattice, not a quota.
    An off-lattice pixel is discarded even when it is the only one."""
    mask, depth = one_pixel(321, 241, 1000)      # odd u and v
    assert backproject(mask, depth, K, stride=4).shape == (0, 3)
    assert backproject(mask, depth, K, stride=1).shape == (1, 3)


# --- contract -------------------------------------------------------------

def test_shape_mismatch_raises():
    """224x224 model output vs 480x640 depth: the node resizes before calling,
    so reaching backproject with mismatched shapes is a bug, not an input."""
    with pytest.raises(ValueError, match="differ"):
        backproject(np.ones((224, 224), np.uint8), blank(1000), K)


def test_output_is_float32_for_pointcloud2():
    """PointCloud2 is built with pts.tobytes() against FLOAT32 fields --
    a float64 array here would silently produce a garbled cloud."""
    mask, depth = one_pixel(320, 240, 1000)
    pts = backproject(mask, depth, K)

    assert pts.dtype == np.float32
    assert pts.shape[1] == 3
    assert backproject(blank(0, np.uint8), depth, K).dtype == np.float32


def test_intrinsics_actually_change_the_result():
    """Guards the reason intrinsics come from live CameraInfo: the OAK-D values
    the offline script hardcoded give a measurably different point."""
    mask, depth = one_pixel(420, 240, 2000)
    oak = np.array([[456.87, 0.0, 379.28],
                    [0.0, 456.87, 233.45],
                    [0.0, 0.0, 1.0]])

    sim_pt = backproject(mask, depth, K)[0]
    oak_pt = backproject(mask, depth, oak)[0]

    assert abs(sim_pt[0] - oak_pt[0]) > 0.2      # ~24 cm apart at 2 m


def test_wrong_depth_scale_silently_empties_the_cloud():
    """Regression guard for the sim's default-parameter trap.

    The sim publishes 32FC1 METRES on /realsense/depth/depth/image_raw (the
    URDF sets <format>R_FLOAT32</format>), but depth_scale defaults to 0.001
    for uint16 millimetres. Applied to metres, an 8 m return becomes 0.008 m,
    falls under min_range, and is dropped -- so the node publishes an empty
    cloud forever with no error. Assert the failure mode so the fix
    (depth_scale: 1.0) is not silently regressed.
    """
    mask = blank(0, np.uint8)
    depth = np.zeros((H, W), np.float32)
    for i, metres in enumerate([1.0, 4.0, 8.0]):
        mask[100, i] = 255
        depth[100, i] = metres

    assert backproject(mask, depth, K, depth_scale=1.0).shape == (3, 3)
    assert backproject(mask, depth, K, depth_scale=0.001).shape == (0, 3)


# --- drivable / non-drivable split ----------------------------------------

def test_split_free_mask_is_drivable():
    """AISENS default: masked (255) pixels are drivable, the rest are not."""
    mask = np.array([[0, 255], [128, 127]], np.uint8)
    drivable, non_drivable = split_mask(mask, threshold=127, semantics='free')

    np.testing.assert_array_equal(drivable, [[False, True], [True, False]])
    np.testing.assert_array_equal(non_drivable, ~drivable)


def test_split_obstacle_mask_is_inverted():
    """semantics='obstacle': masked pixels are the NON-drivable ones."""
    mask = np.array([[0, 255]], np.uint8)
    drivable, non_drivable = split_mask(mask, semantics='obstacle')

    np.testing.assert_array_equal(drivable, [[True, False]])
    np.testing.assert_array_equal(non_drivable, [[False, True]])


def test_split_raw_zero_one_mask_is_all_non_drivable():
    """The 0/1 trap: an unscaled mask sits under the default threshold, so the
    whole image would be marked NON-drivable -- a wall around the robot. The
    inference node must publish pred_mask * 255."""
    mask = np.ones((4, 4), np.uint8)
    drivable, non_drivable = split_mask(mask)

    assert not drivable.any()
    assert non_drivable.all()


def test_split_rejects_unknown_semantics():
    with pytest.raises(ValueError, match="semantics"):
        split_mask(np.zeros((2, 2), np.uint8), semantics='floor')


def test_split_clouds_partition_the_valid_depth():
    """Every pixel with valid depth lands in exactly one cloud; invalid depth
    (0 = no return) lands in neither."""
    mask = blank(0, np.uint8)
    mask[:, : W // 2] = 255                       # left half drivable
    depth = blank(2000)
    depth[0, :] = 0                               # one row with no return

    drivable, non_drivable = split_mask(mask)
    a = backproject(drivable, depth, K)
    b = backproject(non_drivable, depth, K)

    assert a.shape[0] + b.shape[0] == (H - 1) * W
    assert a.shape[0] == b.shape[0] == (H - 1) * W // 2
    assert (a[:, 0] < 0).all() and (b[:, 0] >= 0).all()   # left = -x in optical frame
