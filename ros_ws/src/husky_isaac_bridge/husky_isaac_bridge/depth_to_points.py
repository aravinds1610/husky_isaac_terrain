"""depth_to_points -- Isaac depth image -> /oak/points (PointCloud2) for Nav2's voxel_layer.

The real robot's depthai driver publishes the OAK cloud itself; the sim builds it here.
In:  /oak/stereo/image_raw   32FC1 metres, distance to the image plane, aligned with RGB (RELIABLE: the 3.7 MB
                             image is lost by best-effort subscribers, which is why image_proc/depth_image_proc
                             could not be used: their image_transport subscriptions are best-effort)
     /oak/rgb/camera_info    intrinsics of that image
Out: /oak/points             xyz float32 in the image's frame (oak_rgb_camera_optical_frame), every
                             `decimation`-th pixel in both directions; invalid / out-of-range depth dropped.
"""
import numpy as np
import rclpy
from rclpy.node import Node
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
        self.pub.publish(xyz_cloud(m.header, depth_to_xyz(depth, self.K, self.step, self.min_r, self.max_r)))


def main():
    rclpy.init()
    rclpy.spin(DepthToPoints())


if __name__ == "__main__":
    main()
