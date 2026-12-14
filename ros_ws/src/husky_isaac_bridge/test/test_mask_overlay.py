"""mask_overlay: tint follows the mask, output is downscaled."""
import numpy as np

from husky_isaac_bridge.mask_overlay import overlay


def test_left_drivable_right_not():
    rgb = np.full((800, 1280, 3), 100, np.uint8)
    mask = np.zeros((224, 224), np.uint8)
    mask[:, :112] = 255
    out = overlay(rgb, mask, 2)
    assert out.shape == (400, 640, 3)
    assert out[200, 10, 1] > out[200, 10, 0]      # left: green
    assert out[200, 630, 0] > out[200, 630, 1]    # right: red
