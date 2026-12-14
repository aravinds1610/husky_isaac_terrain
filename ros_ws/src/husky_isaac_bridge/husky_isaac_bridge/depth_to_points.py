"""depth_to_points -- Isaac depth image -> /oak/points (PointCloud2) for Nav2's voxel_layer.

The real robot's depthai driver publishes the OAK cloud itself; the sim builds it here.
In:  /oak/stereo/image_raw   32FC1 metres, distance to the image plane, aligned with RGB (RELIABLE: the 3.7 MB
                             image is lost by best-effort subscribers, which is why image_proc/depth_image_proc
                             could not be used: their image_transport subscriptions are best-effort)
     /oak/rgb/camera_info    intrinsics of that image
Out: /oak/points             xyz float32, every `decimation`-th pixel in both directions; invalid / out-of-range
                             depth dropped. ground_relative false: in the image's frame (as the real driver).
                             ground_relative true (sim default): the points are moved so that, seen from
                             base_footprint, z = height above the LOCAL ground (lowest point of its cell_size
                             column, see ground_relative_cloud), then published in the camera frame. Nav2's 2-D
                             EKF treats the robot as level, so on the sim's hills a pitched robot saw the ground
                             as 0.1-1.5 m obstacles all around (voxel_layer) and every recovery hit "Collision
                             Ahead" (2026-12-14).
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from husky_isaac_bridge.ground_relative_cloud import height_above_local_ground, quat_R
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


def depth_to_xyz(depth, K, step, min_range, max_range):
    """(H,W) float depth (m, along the optical axis) -> (N,3) float32 points in the optical frame."""
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[v, u]
    ok = np.isfinite(z) & (z >= min_range) & (z <= max_range)
    z, u, v = z[ok], u[ok], v[ok]
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1).astype(np.float32)


def xyz_cloud(header, P):
    msg = PointCloud2(header=header, height=1, width=len(P), is_bigendian=False, point_step=12,
                      row_step=12 * len(P), is_dense=True)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate("xyz")]
    msg.data = P.tobytes()
    return msg


class DepthToPoints(Node):
    def __init__(self):
        super().__init__("depth_to_points")
        self.step = self.declare_parameter("decimation", 4).value
        self.min_r = self.declare_parameter("min_range", 0.2).value
        self.max_r = self.declare_parameter("max_range", 8.0).value
        self.ground_relative = self.declare_parameter("ground_relative", True).value
        self.frame = self.declare_parameter("target_frame", "base_footprint").value
        self.cell = self.declare_parameter("cell_size", 0.2).value
        self.T = None  # camera -> target_frame (static, URDF)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        rel = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.K = None
        self.create_subscription(CameraInfo, "/oak/rgb/camera_info", self.on_info, rel)
        self.create_subscription(Image, "/oak/stereo/image_raw", self.on_depth, rel)
        self.pub = self.create_publisher(PointCloud2, "/oak/points", 5)

    def on_info(self, m):
        self.K = list(m.k)

    def on_depth(self, m):
        if self.K is None:
            return
        if m.encoding != "32FC1":
            self.get_logger().error(f"expected 32FC1 depth, got {m.encoding}", throttle_duration_sec=10.0)
            return
        depth = np.frombuffer(m.data, np.float32).reshape(m.height, m.step // 4)[:, :m.width]
        P = depth_to_xyz(depth, self.K, self.step, self.min_r, self.max_r)
        if not self.ground_relative:
            self.pub.publish(xyz_cloud(m.header, P))
            return
        if self.T is None:
            try:
                tf = self.tf.lookup_transform(self.frame, m.header.frame_id, Time())
            except TransformException as e:
                self.get_logger().warn(f"no {self.frame} <- {m.header.frame_id} yet: {e}", throttle_duration_sec=5.0)
                return
            t, q = tf.transform.translation, tf.transform.rotation
            self.T = (quat_R(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z]))
        R, t = self.T
        Q = P.astype(np.float64) @ R.T + t
        if len(Q):
            Q[:, 2] = height_above_local_ground(Q, self.cell)
        # back into the camera frame: the cloud's frame origin is the voxel layer's ray-trace origin, and
        # base_footprint (-0.14 m in odom) lies below the voxel grid (origin_z 0), so nothing was ever cleared
        # ("Sensor origin ... out of map bounds", 2026-12-14)
        self.pub.publish(xyz_cloud(m.header, ((Q - t) @ R).astype(np.float32)))


def main():
    rclpy.init()
    node = DepthToPoints()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C / launch shutdown: exit 0, no traceback
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
