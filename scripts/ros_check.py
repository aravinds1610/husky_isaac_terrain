"""ROS-side check of the OAK-D topics, run with the SYSTEM python while run_sim.py is playing.

Run:  python3 scripts/ros_check.py [--seconds 10] [--out renders/]      Exit 0 = all pass.
Measures topic rates over the window, checks sizes/encodings/frames, saves the last
colour image and a depth visualisation as PNGs.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "renders"))
ap.add_argument("--best-effort", action="store_true",
                help="subscribe best-effort (as sensor-data consumers do): large images get dropped "
                     "when any of their UDP packets is lost; default is RELIABLE, matching the publisher")
ap.add_argument("--hz", type=float, default=10.0, help="expected camera rate in sim time")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=800)
args = ap.parse_args()

EXPECT = {"w": args.width, "h": args.height, "frame": "oak_rgb_camera_optical_frame", "hz": args.hz}
TOPICS = {"/oak/rgb/image_raw": Image, "/oak/stereo/image_raw": Image,
          "/oak/rgb/camera_info": CameraInfo, "/clock": Clock}


class Collector(Node):
    def __init__(self):
        super().__init__("oak_topic_check")
        self.stamps = {t: [] for t in TOPICS}
        self.last = {}
        self.sim = {}  # sim-time stamps per topic
        for topic, typ in TOPICS.items():
            # RELIABLE (default) matches the Isaac publisher and re-sends lost packets
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE) if not args.best_effort \
                else qos_profile_sensor_data
            self.create_subscription(typ, topic, lambda m, t=topic: self.cb(t, m), qos)

    def cb(self, topic, msg):
        self.stamps[topic].append(time.monotonic())
        self.last[topic] = msg
        st = msg.header.stamp if hasattr(msg, "header") else msg.clock
        self.sim.setdefault(topic, []).append(st.sec + st.nanosec * 1e-9)


rclpy.init()
node = Collector()
end = time.monotonic() + args.seconds
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)

results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# Rates are judged in SIM time (header stamps): the sensor runs at 10 Hz of simulated time.
# Wall-clock rate = sim rate x real-time factor, reported for information.
clk = node.sim.get("/clock", [])
wall = node.stamps["/clock"]
rtf = (clk[-1] - clk[0]) / (wall[-1] - wall[0]) if len(clk) > 2 else 0.0
print(f"[info] real-time factor {rtf:.2f} (sim seconds per wall second)")
for topic in TOPICS:
    s, ts = node.stamps[topic], np.array(node.sim.get(topic, []))
    wall_hz = (len(s) - 1) / (s[-1] - s[0]) if len(s) > 2 else 0.0
    if topic == "/clock":
        check(f"{topic} flowing", len(s) > 20, f"{len(s)} msgs, {wall_hz:.1f} Hz wall")
        continue
    sim_hz = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0
    gaps = np.diff(ts)
    missed = int(np.sum(np.round(gaps * EXPECT["hz"]) - 1)) if len(gaps) else 0
    check(f"{topic} rate", abs(sim_hz - EXPECT["hz"]) < 0.1 * EXPECT["hz"] and missed == 0,
          f"{len(s)} msgs, {sim_hz:.1f} Hz sim time, {wall_hz:.1f} Hz wall; "
          f"stamp gaps {gaps.min() if len(gaps) else 0:.3f}..{gaps.max() if len(gaps) else 0:.3f} s, "
          f"~{missed} frames missing")

out = Path(args.out)
out.mkdir(exist_ok=True)
rgb = node.last.get("/oak/rgb/image_raw")
if rgb:
    check("rgb image", (rgb.width, rgb.height, rgb.header.frame_id) == (EXPECT["w"], EXPECT["h"], EXPECT["frame"]),
          f"{rgb.width}x{rgb.height} {rgb.encoding} frame {rgb.header.frame_id} stamp {rgb.header.stamp.sec}.{rgb.header.stamp.nanosec:09d}")
    ch = {"rgb8": 3, "rgba8": 4, "bgr8": 3}.get(rgb.encoding)
    if ch:
        a = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.step)[:, : rgb.width * ch].reshape(rgb.height, rgb.width, ch)
        a = a[..., :3] if rgb.encoding != "bgr8" else a[..., ::-1]
        PILImage.fromarray(np.ascontiguousarray(a)).save(out / "ros_oak_rgb.png")
        check("rgb not blank", a.std() > 5, f"mean {a.mean():.0f} std {a.std():.0f} -> {out / 'ros_oak_rgb.png'}")
dep = node.last.get("/oak/stereo/image_raw")
if dep:
    check("depth image", (dep.width, dep.height, dep.encoding, dep.header.frame_id) ==
          (EXPECT["w"], EXPECT["h"], "32FC1", EXPECT["frame"]),
          f"{dep.width}x{dep.height} {dep.encoding} frame {dep.header.frame_id}")
    if dep.encoding == "32FC1":
        d = np.frombuffer(dep.data, np.float32).reshape(dep.height, dep.step // 4)[:, : dep.width]
        fin = d[np.isfinite(d) & (d > 0)]
        bottom = d[-40:, dep.width // 2 - 40: dep.width // 2 + 40]  # ground just in front of the robot
        check("depth values", fin.size > 0.5 * d.size,
              f"{fin.size / d.size:.0%} finite; min {fin.min():.2f} m, median {np.median(fin):.2f} m; "
              f"bottom-centre median {np.median(bottom[np.isfinite(bottom)]):.2f} m")
        vis = np.clip(np.nan_to_num(d, nan=0, posinf=30) / 30.0, 0, 1)  # 0..30 m -> black..white
        PILImage.fromarray((vis * 255).astype(np.uint8)).save(out / "ros_oak_depth.png")
info = node.last.get("/oak/rgb/camera_info")
if info:
    fx = info.k[0]
    hfov = 2 * np.arctan(info.width / 2 / fx) if fx else 0
    check("camera_info", (info.width, info.height) == (EXPECT["w"], EXPECT["h"]) and abs(hfov - 2 * np.arctan(640 / 761.4478)) < 0.005,
          f"{info.width}x{info.height} fx {fx:.1f} cx {info.k[2]:.1f} cy {info.k[5]:.1f} -> HFOV {hfov:.3f} rad, "
          f"model {info.distortion_model}")

for t in TOPICS:
    if t not in node.last:
        check(f"{t} received", False, "no messages")
ok = all(results)
print("RESULT:", "ALL PASS" if ok else "FAILURES")
node.destroy_node()
rclpy.shutdown()
sys.exit(0 if ok else 1)
