"""
Republish FAST-LIO odometry as base_link odometry, for the EKF.

FAST-LIO's /Odometry is the pose of its IMU frame (`body`, = livox_imu_link in
the URDF) relative to where that IMU was at start-up (`camera_init`). On this
robot the LiDAR sits on the sensor arch, ~0.26 m behind base_link, so that pose
is not base_link's pose:

- off-centre, turning in place reads as the body sweeping a circle;
- mounted turned (e.g. 180 deg, as the arch was modelled at first), forward
  motion reads as -x in camera_init.

Fusing it raw as `odom1` (x, y, yaw) would make the EKF fight the wheel
odometry. robot_localization's `odom1_pose_use_child_frame` cannot fix this:
`body` is only connected to base_link through the EKF's own estimate, so it
would feed the filter its own output.

This node looks up the mount offset T(base_link -> body) once from TF (static,
from the URDF), then:

1. publishes the static odom -> camera_init = T(base_link -> body). That places
   camera_init (and FAST-LIO's /cloud_registered, /path) correctly in odom.
   It replaces the identity static fast_lio.launch.py used to publish.
2. republishes every /Odometry as T(odom -> base_link) on ~/odom
   (default /odometry/lio), which localization.yaml fuses as odom1.

Like the identity static before it, this assumes FAST-LIO and the EKF start
together with the robot standing still, so odom and camera_init share the
robot's start pose.
"""

from geometry_msgs.msg import TransformStamped
from husky_bringup.pose_math import body_to_base, rotate_covariance
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener


class LioBaseOdom(Node):

    def __init__(self):
        super().__init__('lio_base_odom')
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        self.base_frame = self.declare_parameter('base_frame', 'base_link').value
        self.body_frame = self.declare_parameter('body_frame', 'livox_imu_link').value
        self.camera_init_frame = self.declare_parameter('camera_init_frame', 'camera_init').value
        self.publish_camera_init_tf = self.declare_parameter('publish_camera_init_tf', True).value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self.mount = None

        self.pub = self.create_publisher(Odometry, '~/odom', 10)
        self.sub = self.create_subscription(
            Odometry, 'Odometry', self.on_odometry, qos_profile_sensor_data)
        self.timer = self.create_timer(0.5, self.lookup_mount)

    def lookup_mount(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.body_frame, Time())
        except TransformException as exc:
            self.get_logger().info(
                f'waiting for {self.base_frame} -> {self.body_frame} (URDF): {exc}',
                throttle_duration_sec=5.0)
            return
        t, r = tf.transform.translation, tf.transform.rotation
        self.mount = ((t.x, t.y, t.z), (r.x, r.y, r.z, r.w))
        self.timer.cancel()
        self.get_logger().info(
            f'{self.body_frame} sits at ({t.x:.3f}, {t.y:.3f}, {t.z:.3f}) in '
            f'{self.base_frame}; republishing /Odometry at {self.base_frame}')

        if self.publish_camera_init_tf:
            static = TransformStamped()
            static.header.stamp = self.get_clock().now().to_msg()
            static.header.frame_id = self.odom_frame
            static.child_frame_id = self.camera_init_frame
            static.transform = tf.transform
            self.static_broadcaster.sendTransform(static)

    def on_odometry(self, msg):
        if self.mount is None:
            return
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        (x, y, z), (qx, qy, qz, qw) = body_to_base(
            self.mount, ((p.x, p.y, p.z), (o.x, o.y, o.z, o.w)))

        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.odom_frame
        out.child_frame_id = self.base_frame
        out.pose.pose.position.x = x
        out.pose.pose.position.y = y
        out.pose.pose.position.z = z
        out.pose.pose.orientation.x = qx
        out.pose.pose.orientation.y = qy
        out.pose.pose.orientation.z = qz
        out.pose.pose.orientation.w = qw
        out.pose.covariance = rotate_covariance(msg.pose.covariance, self.mount[1])
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = LioBaseOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
