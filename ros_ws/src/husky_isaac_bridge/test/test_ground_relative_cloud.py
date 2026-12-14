"""ground_relative_cloud: slopes drop out of the 0.15-1.0 m slice, obstacles on a slope stay."""
import numpy as np

from husky_isaac_bridge.ground_relative_cloud import height_above_local_ground


def test_slope_is_ground_and_rock_on_it_is_not():
    x, y = np.meshgrid(np.arange(2, 12, 0.05), np.arange(-3, 3, 0.05))
    ground = np.c_[x.ravel(), y.ravel(), np.tan(np.radians(14)) * x.ravel()]  # 14 deg hill
    rock = np.array([[8.0, 0.0, np.tan(np.radians(14)) * 8.0 + h] for h in np.arange(0.2, 0.8, 0.05)])
    h = height_above_local_ground(np.vstack([ground, rock]), 0.4)
    assert (h[:len(ground)] < 0.15).all()               # the whole hill is below the slice
    assert (h[len(ground):] > 0.15).all()               # the rock is in it


def test_canopy_without_ground_below_stays_out_of_the_slice():
    """A cell that only holds canopy (1.8-2.6 m up, ground hidden) must not become its own ground."""
    canopy = np.array([[4.0 + 0.01 * i, 0.1, 1.8 + 0.1 * i] for i in range(9)])
    h = height_above_local_ground(canopy, 0.4)
    assert (h > 1.0).all()


def test_scan_height_drops_canopy_keeps_rock_and_drops_hill():
    from husky_isaac_bridge.ground_relative_cloud import scan_height
    canopy = np.array([[6.0, 0.0, 1.4 + 0.1 * i] for i in range(8)])          # no ground under it in view
    rock = np.array([[3.0, 1.0, z] for z in np.arange(0.0, 0.6, 0.05)])         # on flat ground
    x = np.arange(4, 12, 0.05)
    hill = np.c_[x, np.zeros_like(x), np.tan(np.radians(14)) * (x - 4)]         # rises ahead
    h = scan_height(np.vstack([canopy, rock, hill]), 0.4)
    in_slice = (h >= 0.15) & (h <= 1.0)
    assert not in_slice[:8].any()                    # canopy out
    assert in_slice[8:20].sum() >= 8                 # rock (0.15-0.55 m) in
    assert not in_slice[20:].any()                   # hill out
