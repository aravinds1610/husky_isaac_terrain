"""mask_overlay -- model D's drivable mask drawn on the camera frame it was computed from (for viewing in RViz).

RViz shows the newest camera image next to the newest mask, but the mask is ~0.8 s sim (~3 s wall in the GUI sim)
older, so the two never line up. This keeps the last `buffer` s of camera frames by stamp and, for each mask,
publishes that frame with drivable pixels tinted green and the rest tinted red, at 1/`scale` size.
In:  /oak/rgb/image_raw (rgb8), /perception/mask (mono8, stamped with the camera frame's stamp)
Out: /perception/overlay (rgb8)
"""
from collections import deque

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def overlay(rgb, mask, scale):
    """rgb (H,W,3) uint8, mask (h,w) uint8 (any size) -> tinted (H/scale, W/scale, 3) uint8."""
    img = rgb[::scale, ::scale].astype(np.float32)
    H, W = img.shape[:2]
    rows = (np.arange(H) * mask.shape[0] / H).astype(int)
    cols = (np.arange(W) * mask.shape[1] / W).astype(int)
    drivable = mask[rows][:, cols] > 127
    tint = np.where(drivable[..., None], [0, 255, 0], [255, 0, 0]).astype(np.float32)
    return (0.6 * img + 0.4 * tint).astype(np.uint8)


class MaskOverlay(Node):
    def __init__(self):
        super().__init__("mask_overlay")
        self.buffer = self.declare_parameter("buffer", 5.0).value   # sim seconds of camera frames kept
        self.scale = self.declare_parameter("scale", 2).value
        rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.frames = deque()
        self.create_subscription(Image, "/oak/rgb/image_raw", self.on_cam, rel)
        self.create_subscription(Image, "/perception/mask", self.on_mask, rel)
        self.pub = self.create_publisher(Image, "/perception/overlay", rel)

    def on_cam(self, m):
        self.frames.append(m)
        while self.frames and stamp(self.frames[-1]) - stamp(self.frames[0]) > self.buffer:
            self.frames.popleft()

    def on_mask(self, m):
        t = stamp(m)
        match = min(self.frames, key=lambda f: abs(stamp(f) - t), default=None)
        if match is None or abs(stamp(match) - t) > 0.06:
            self.get_logger().warn(f"no camera frame within 0.06 s of mask {t:.2f}", throttle_duration_sec=10.0)
            return
        rgb = np.frombuffer(match.data, np.uint8).reshape(match.height, match.step)[:, :match.width * 3]
        mask = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width]
        out = overlay(rgb.reshape(match.height, match.width, 3), mask, self.scale)
        msg = Image(header=m.header, height=out.shape[0], width=out.shape[1], encoding="rgb8", is_bigendian=0,
                    step=out.shape[1] * 3, data=out.tobytes())
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = MaskOverlay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C / launch shutdown: exit 0, no traceback
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
