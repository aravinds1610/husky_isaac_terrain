"""isaac_to_livox -- Isaac Sim RTX lidar cloud -> Livox CustomMsg, so FAST-LIO runs with the real robot's
config (fastlio_mid360_real.yaml: lidar_type 1, scan_line 4, timestamp_unit 3) unchanged.

In:  /livox/points_raw  sensor_msgs/PointCloud2 from Isaac's ROS2RtxLidarHelper, one full 10 Hz scan in
     livox_frame, fields x y z intensity (float32) and timestamp (uint64 ns of sim time, sent as two uint32)
Out: /livox/lidar       livox_ros_driver2/CustomMsg as livox_ros_driver2 publishes it (xfer_format 1):
     header.stamp = timebase = time of the first point, offset_time = ns since then, frame livox_frame

line:          the MID-360 has 4 laser lines; FAST-LIO keeps points with line < scan_line (4). The stand-in
               profile has N_LINES evenly spaced elevations; a point's line is its emitter index mod 4,
               recovered from its elevation (the profile's emitters sit at the sensor origin).
reflectivity:  Isaac's normalised intensity x reflectivity_scale, clipped to 0..255.
tag:           0x10 (return 1, normal point), which FAST-LIO's Livox handler accepts.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2

from livox_ros_driver2.msg import CustomMsg, CustomPoint

# must match scripts/make_mid360.py
ELEV_MIN_DEG, ELEV_MAX_DEG, N_LINES = -7.0, 52.0, 40
LIVOX_LINES = 4
TAG_NORMAL = 0x10


def cloud_fields(msg):
    """PointCloud2 from Isaac -> xyz (N,3) float32, intensity (N,), t_ns (N,) uint64."""
    arr = pc2.read_points(msg, skip_nans=True)
    xyz = np.stack([arr['x'], arr['y'], arr['z']], axis=1).astype(np.float32)
    inten = arr['intensity'].astype(np.float32) if 'intensity' in arr.dtype.names else np.zeros(len(arr), np.float32)
    names = arr.dtype.names
    if 'timestamp' in names:
        t_ns = arr['timestamp'].astype(np.uint64)
    elif 'timestamp_0' in names:  # uint32 x 2, little endian: low word first
        t_ns = arr['timestamp_0'].astype(np.uint64) | (arr['timestamp_1'].astype(np.uint64) << np.uint64(32))
    else:
        raise ValueError(f'no timestamp field in {names}')
    return xyz, inten, t_ns


def lines_from_elevation(xyz):
    r = np.linalg.norm(xyz, axis=1)
    el = np.degrees(np.arcsin(np.clip(xyz[:, 2] / np.maximum(r, 1e-9), -1, 1)))
    step = (ELEV_MAX_DEG - ELEV_MIN_DEG) / (N_LINES - 1)
    emitter = np.clip(np.round((el - ELEV_MIN_DEG) / step), 0, N_LINES - 1).astype(np.int64)
    return (emitter % LIVOX_LINES).astype(np.uint8)


def convert(xyz, intensity, t_ns, reflectivity_scale=255.0):
    """-> (timebase_ns, offset_ns uint32, xyz float32, reflectivity uint8, line uint8), sorted by time."""
    if len(t_ns) == 0:
        return 0, np.zeros(0, np.uint32), np.zeros((0, 3), np.float32), np.zeros(0, np.uint8), np.zeros(0, np.uint8)
    order = np.argsort(t_ns, kind='stable')
    xyz, intensity, t_ns = xyz[order], intensity[order], t_ns[order]
    timebase = int(t_ns[0])
    offset = (t_ns - np.uint64(timebase)).astype(np.uint32)
    refl = np.clip(np.round(intensity * reflectivity_scale), 0, 255).astype(np.uint8)
    return timebase, offset, xyz, refl, lines_from_elevation(xyz)


class IsaacToLivox(Node):
    def __init__(self):
        super().__init__('isaac_to_livox')
        self.scale = float(self.declare_parameter('reflectivity_scale', 255.0).value)
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(CustomMsg, self.declare_parameter('output_topic', '/livox/lidar').value, qos)
        self.create_subscription(PointCloud2, self.declare_parameter('input_topic', '/livox/points_raw').value,
                                 self.on_cloud, qos)

    def on_cloud(self, msg):
        xyz, inten, t_ns = cloud_fields(msg)
        timebase, offset, xyz, refl, line = convert(xyz, inten, t_ns, self.scale)
        if len(offset) == 0:
            return
        out = CustomMsg()
        out.header.frame_id = msg.header.frame_id
        out.header.stamp.sec, out.header.stamp.nanosec = divmod(timebase, 1_000_000_000)
        out.timebase = timebase
        out.point_num = len(offset)
        out.lidar_id = 0
        out.points = [CustomPoint(offset_time=int(o), x=float(p[0]), y=float(p[1]), z=float(p[2]),
                                  reflectivity=int(r), tag=TAG_NORMAL, line=int(ln))
                      for o, p, r, ln in zip(offset, xyz, refl, line)]
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = IsaacToLivox()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
