"""Record a side-by-side video of a running sim: OAK-D camera | latest model D overlay.

Run (sim stack running, ROS 2 + ros_ws sourced):
    python3 scripts/record_video.py --seconds 200 --out DIR --length 30
Writes DIR/frames/*.jpg (one per camera frame, stamped with sim time) and DIR/run.mp4 lasting
--length seconds (the run is sped up or slowed down to fit). Topics only: no extra rendering in the sim.
"""
import argparse
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

W, H = 640, 400  # each half


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def label(img, text, y=28):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


class Rec(Node):
    def __init__(self, frames):
        super().__init__("record_video", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", value=True)])
        q = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.frames, self.n, self.overlay, self.t_overlay = frames, 0, None, None
        self.create_subscription(Image, "/oak/rgb/image_raw", self.on_cam, q)
        self.create_subscription(Image, "/aisens/overlay", self.on_overlay, q)

    def on_overlay(self, m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)  # bgr8
        self.overlay, self.t_overlay = cv2.resize(img, (W, H)), stamp(m.header)

    def on_cam(self, m):
        t = stamp(m.header)
        cam = cv2.cvtColor(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3), cv2.COLOR_RGB2BGR)
        left = cv2.resize(cam, (W, H))
        label(left, f"OAK-D camera   sim t {t:6.1f} s")
        if self.overlay is None:
            right = np.zeros((H, W, 3), np.uint8)
            label(right, "model D: waiting for first mask")
        else:
            right = self.overlay.copy()
            label(right, f"model D floor (green)   frame age {t - self.t_overlay:4.1f} s")
        cv2.imwrite(str(self.frames / f"{self.n:05d}.jpg"), np.hstack([left, right]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=200.0, help="wall seconds to record")
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=float, default=30.0, help="video length in seconds")
    a = ap.parse_args()
    frames = Path(a.out) / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    n = Rec(frames)
    end = time.monotonic() + a.seconds
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    fps = max(n.n / a.length, 1.0)
    mp4 = Path(a.out) / "run.mp4"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.3f}", "-i",
                        str(frames / "%05d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)])
    print(f"[video] {n.n} frames at {fps:.1f} fps -> {mp4} (ffmpeg exit {r.returncode})")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
