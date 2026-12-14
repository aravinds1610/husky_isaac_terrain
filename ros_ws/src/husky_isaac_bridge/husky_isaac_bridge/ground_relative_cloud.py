"""ground_relative_cloud -- LiDAR cloud with height measured from the LOCAL ground, for pointcloud_to_laserscan.

pointcloud_to_laserscan slices 0.15-1.0 m above base_footprint, a flat plane through the robot. On hilly terrain a
slope rising ahead enters that slice a few metres out and /scan reports the hillside as a wall (2026-12-14: only
13% of /scan hits landed on obstacles in the sim's hills). This node re-expresses every point's z as its height
above the lowest point of its grid cell (cell_size, default 0.4 m), so the same slice means "0.15-1.0 m above the
ground right there": slopes up to atan(0.15/0.4) ~ 20 deg fall out, rocks, trunks and fences stay. Points more
than flat_max_height above the robot's ground plane are moved out of the slice (canopy; see scan_height).

In:  cloud_in   (default /cloud_registered_body, FAST-LIO's current scan)
Out: cloud_out  (default /cloud_ground_relative), frame target_frame (base_footprint), z = height above local ground
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
import sensor_msgs_py.point_cloud2 as pc2
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener


def quat_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def scan_height(P, cell, flat_max=1.0, out_of_slice=99.0):
    """Height for pointcloud_to_laserscan's 0.15-1.0 m slice: above the LOCAL ground (hills drop out), but a point
    more than flat_max above the robot's own ground plane is sent out of the slice (canopy drops out).

    Why both: the MID-360 looks at most 7 deg down, so from 0.92 m it sees no ground closer than ~7.5 m. There a
    cell's lowest point is often canopy or a rock top, and "height above the lowest point" lets canopy into /scan
    (2026-12-14: 68% of /scan hits were tree canopy). The flat test alone turns rising slopes into walls."""
    h = height_above_local_ground(P, cell)
    return np.where(P[:, 2] > flat_max, out_of_slice, h)


def height_above_local_ground(P, cell, max_slope_deg=20.0, margin=0.3):
    """(N,3) points in base_footprint (z up, robot at the origin) -> (N,) height above the local ground.

    The local ground is the lowest point of the point's cell x cell column, IF that could be ground: no higher
    than a max_slope_deg hill could rise at that distance (+ margin). Otherwise the cell holds no ground return
    (e.g. only tree canopy, the ground under it hidden) and the robot's own ground plane (z = 0) is used, so
    canopy stays high above the slice instead of becoming "ground" itself (2026-12-14: canopy 3.6-4.9 m from
    tree centres showed up in /scan)."""
    keys = np.floor(P[:, :2] / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    mins = np.full(inv.max() + 1 if len(inv) else 0, np.inf)
    np.minimum.at(mins, inv, P[:, 2])
    ground = mins[inv]
    reach = np.hypot(P[:, 0], P[:, 1]) * np.tan(np.radians(max_slope_deg)) + margin
    ground = np.where(np.abs(ground) <= reach, ground, 0.0)
    return P[:, 2] - ground


class GroundRelativeCloud(Node):
    def __init__(self):
        super().__init__("ground_relative_cloud")
        self.frame = self.declare_parameter("target_frame", "base_footprint").value
        self.cell = self.declare_parameter("cell_size", 0.4).value
        self.flat_max = self.declare_parameter("flat_max_height", 1.0).value  # = the slice top in livox_slam_launch
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.pub = self.create_publisher(PointCloud2, "cloud_out", qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "cloud_in", self.on_cloud, qos_profile_sensor_data)

    def on_cloud(self, m):
        try:
            tf = self.tf.lookup_transform(self.frame, m.header.frame_id, Time.from_msg(m.header.stamp),
                                          timeout=Duration(seconds=0.05))
        except TransformException as e:
            self.get_logger().warn(f"no {self.frame} <- {m.header.frame_id}: {e}", throttle_duration_sec=5.0)
            return
        P = pc2.read_points_numpy(m, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        if len(P) == 0:
            return
        t, q = tf.transform.translation, tf.transform.rotation
        P = P @ quat_R(q.x, q.y, q.z, q.w).T + (t.x, t.y, t.z)
        P[:, 2] = scan_height(P, self.cell, self.flat_max)
        out = PointCloud2(header=m.header, height=1, width=len(P), is_bigendian=False, point_step=12,
                          row_step=12 * len(P), is_dense=True)
        out.header.frame_id = self.frame
        out.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate("xyz")]
        out.data = P.astype(np.float32).tobytes()
        self.pub.publish(out)


def main():
    rclpy.init()
    node = GroundRelativeCloud()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C / launch shutdown: exit 0, no traceback
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
