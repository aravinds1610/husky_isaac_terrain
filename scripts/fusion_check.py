"""Record model D's outputs from a running sim stack: rates, latency, mask contract, sample overlays.

Run (sim + isaac_to_livox + fastlio_mapping + fusion_node running, ROS 2 + ros_ws sourced):
    python3 scripts/fusion_check.py --seconds 120 --out DIR
Latency = sim clock when the mask arrives - the camera stamp it carries (sim seconds).
Saves DIR/overlay_<sim time>.png every --every sim seconds for a visual check.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class Rec(Node):
    def __init__(self, out, every):
        super().__init__("fusion_check", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", value=True)])
        q = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.out, self.every, self.next_save = out, every, 0.0
        self.cam, self.mask, self.lat, self.floor, self.bad = [], [], [], [], []
        self.create_subscription(Image, "/oak/rgb/image_raw", lambda m: self.cam.append(stamp(m.header)), q)
        self.create_subscription(Image, "/perception/mask", self.on_mask, q)
        self.create_subscription(Image, "/aisens/overlay", self.on_overlay, q)

    def on_mask(self, m):
        t = stamp(m.header)
        self.mask.append((t, time.monotonic()))
        now = self.get_clock().now().nanoseconds * 1e-9
        self.lat.append(now - t)
        a = np.frombuffer(m.data, np.uint8)
        if m.encoding != "mono8" or (m.width, m.height) != (1280, 800) or not np.isin(a, (0, 255)).all():
            self.bad.append(f"{m.encoding} {m.width}x{m.height} values {np.unique(a)[:5]}")
        self.floor.append((a > 0).mean())

    def on_overlay(self, m):
        t = stamp(m.header)
        if t >= self.next_save:
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            cv2.imwrite(str(self.out / f"overlay_{t:06.1f}.png"), img)  # bgr8, as published
            self.next_save = t + self.every


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=120.0, help="wall seconds to record")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=15.0, help="sim seconds between saved overlays")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    n = Rec(out, a.every)
    end = time.monotonic() + a.seconds
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    ok = len(n.mask) >= 2
    if n.cam and len(n.cam) >= 2:
        print(f"[info] camera: {(len(n.cam) - 1) / (n.cam[-1] - n.cam[0]):.1f} Hz sim")
    if ok:
        ts = np.array([m[0] for m in n.mask])
        wall = n.mask[-1][1] - n.mask[0][1]
        lat = np.array(n.lat)
        print(f"[info] masks: {len(ts)}, {(len(ts) - 1) / (ts[-1] - ts[0]):.2f} Hz sim, "
              f"{(len(ts) - 1) / wall:.2f} Hz wall; floor {100 * np.mean(n.floor):.0f}% mean")
        print(f"[info] latency camera stamp -> mask (sim s): median {np.median(lat):.2f}, max {lat.max():.2f}")
        print(f"[{'PASS' if not n.bad else 'FAIL'}] mask contract mono8 1280x800 0/255: "
              f"{len(n.bad)} bad {n.bad[:2]}")
        ok &= not n.bad
    else:
        print(f"[FAIL] {len(n.mask)} masks received")
    print(f"[info] overlays saved: {sorted(p.name for p in out.glob('overlay_*.png'))}")
    print("RESULT:", "PASS" if ok else "FAIL")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
