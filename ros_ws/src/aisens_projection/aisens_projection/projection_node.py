"""Segmentation mask + depth -> drivable / non-drivable PointCloud2s for Nav2.

WHAT THE MASK MEANS
-------------------
The AISENS masks are the DRIVABLE GROUND, not obstacles (verified on all 10
frames of the FAPS recording: the top half of every mask is empty, and the
team's labeling_visualization/ images carry the label "floor"). So
`mask_semantics` defaults to 'free'. Set 'obstacle' if a model ever segments
hazards instead; the node then inverts the mask and the wiring below holds.

TWO CLOUDS, TWO ROLES
---------------------
Every pixel with valid depth lands in exactly one of:

  drivable_topic      (/perception/drivable_points)      -> CLEARING only
  non_drivable_topic  (/perception/non_drivable_points)  -> MARKING only

Clearing alone is not enough to keep the robot on a path: a grass verge or a
kerb that the LiDAR cannot see would never be marked, and Nav2 would happily
plan across it. Marking the non-drivable ground is what turns "the camera says
this is the path" into "the planner stays on the path". Both feed a dedicated
`semantic_layer` (nav2_costmap_2d::ObstacleLayer) in navigation_params.yaml:

  semantic_layer:
    observation_sources: drivable non_drivable
    drivable:      {marking: False, clearing: True,  min_obstacle_height: -0.6}
    non_drivable:  {marking: True,  clearing: False, min_obstacle_height: -0.6,
                    max_obstacle_height: 0.2}

Two details that each silently disable the layer if missed:
  * min_obstacle_height must be NEGATIVE. The points are ground points, and
    base_link (z = 0 in odom/map) is 0.13 m above the floor, so the ground sits
    at z ~ -0.13. The default 0.0 drops every point.
  * non_drivable max_obstacle_height is low on purpose. The layer classifies
    GROUND; tall things are the LiDAR's and the OAK voxel layer's job. Without
    the cap a person seen once by the camera stays painted in the global
    costmap until the camera happens to see floor behind them.

Within one costmap update ObstacleLayer clears first and marks second, so a
drivable ray passing over a non-drivable cell never erases it.

WHY POINT CLOUDS AND NOT AN OccupancyGrid
-----------------------------------------
A frontier is the boundary between FREE and UNKNOWN, so anything writing a grid
must get "unknown" exactly right or it silently erases the frontiers in front of
the robot and explore_lite stops early with no error. Nav2's obstacle layer
already does that bookkeeping: rays clear, endpoints mark, untouched cells stay
UNKNOWN.

The geometric `scan` and `oak_depth` sources stay in their own layers. A learned
model must never be the only thing between the robot and an obstacle.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header
import message_filters
from cv_bridge import CvBridge
import tf2_ros
from tf2_ros import TransformException
from scipy.spatial.transform import Rotation

from aisens_projection.projection import backproject, split_mask


class ProjectionNode(Node):
    def __init__(self):
        super().__init__('semantic_projection')

        self.declare_parameter('mask_topic', '/perception/mask')
        self.declare_parameter('depth_topic', '/realsense/depth/depth/image_raw')
        self.declare_parameter('camera_info_topic', '/realsense/color/camera_info')
        self.declare_parameter('drivable_topic', '/perception/drivable_points')
        self.declare_parameter('non_drivable_topic', '/perception/non_drivable_points')
        self.declare_parameter('publish_non_drivable', True)
        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('depth_scale', 0.001)   # uint16 mm -> m; 1.0 if 32FC1 metres
        self.declare_parameter('min_range', 0.3)
        self.declare_parameter('max_range', 8.0)
        self.declare_parameter('stride', 4)
        self.declare_parameter('sync_slop', 0.05)
        # Depth arrives every frame, the mask only after inference (~0.1-0.3 s
        # on the Orin). The synchroniser must still hold the matching depth
        # frame when the mask comes in: 30 frames is 1 s of 30 Hz depth.
        self.declare_parameter('sync_queue_size', 30)
        self.declare_parameter('mask_threshold', 127)
        # 'free'     -> masked pixels are drivable ground (AISENS default)
        # 'obstacle' -> masked pixels are NOT drivable (mask is inverted)
        self.declare_parameter('mask_semantics', 'free')
        # Optical frame of the depth image, for sources whose header names another
        # frame (Gazebo stamps the camera link). Empty = trust the header.
        self.declare_parameter('camera_frame', '')

        gp = lambda n: self.get_parameter(n).get_parameter_value()
        self.target_frame = gp('target_frame').string_value
        self.camera_frame = gp('camera_frame').string_value
        self.depth_scale = gp('depth_scale').double_value
        self.min_range = gp('min_range').double_value
        self.max_range = gp('max_range').double_value
        self.stride = gp('stride').integer_value
        self.mask_threshold = gp('mask_threshold').integer_value
        self.mask_semantics = gp('mask_semantics').string_value
        if self.mask_semantics not in ('free', 'obstacle'):
            raise ValueError(f"mask_semantics must be 'free' or 'obstacle', "
                             f"got '{self.mask_semantics}'")
        self.publish_non_drivable = gp('publish_non_drivable').bool_value

        self.bridge = CvBridge()
        self.K = None
        self.tf_buffer = tf2_ros.Buffer()
        # Own thread: on_pair blocks up to 0.1 s in lookup_transform, and in a
        # single-threaded executor the listener could not receive TF meanwhile.
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=True)

        # Intrinsics come from the live CameraInfo, never hardcoded. The offline
        # script this replaces had OAK-D values baked in (fx=456.87, cx=379.28),
        # which are silently wrong for any other camera -- including the sim.
        self.create_subscription(CameraInfo, gp('camera_info_topic').string_value,
                                 self.camera_info_cb, 10)

        mask_sub = message_filters.Subscriber(self, Image, gp('mask_topic').string_value)
        depth_sub = message_filters.Subscriber(self, Image, gp('depth_topic').string_value)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [mask_sub, depth_sub], queue_size=gp('sync_queue_size').integer_value,
            slop=gp('sync_slop').double_value)
        self.sync.registerCallback(self.on_pair)

        self.pub_drivable = self.create_publisher(
            PointCloud2, gp('drivable_topic').string_value, 10)
        self.pub_non_drivable = self.create_publisher(
            PointCloud2, gp('non_drivable_topic').string_value, 10)
        self.get_logger().info(
            f"semantic_projection up: mask={self.mask_semantics} "
            f"(masked pixels are {'DRIVABLE' if self.mask_semantics == 'free' else 'NOT drivable'}) "
            f"target_frame={self.target_frame} max_range={self.max_range} "
            f"stride={self.stride} non_drivable={'on' if self.publish_non_drivable else 'off'}")

    def camera_info_cb(self, msg):
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.get_logger().info(
                f"intrinsics from CameraInfo: fx={self.K[0,0]:.2f} fy={self.K[1,1]:.2f} "
                f"cx={self.K[0,2]:.2f} cy={self.K[1,2]:.2f}")

    def on_pair(self, mask_msg, depth_msg):
        if self.K is None:
            self.get_logger().warn("waiting for CameraInfo", throttle_duration_sec=5.0)
            return
        try:
            mask = self.bridge.imgmsg_to_cv2(mask_msg, 'mono8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f"cv_bridge: {e}")
            return

        # The model runs at its own resolution (224x224 for AISENS); depth comes
        # at sensor resolution. Intrinsics describe the DEPTH image, so scale the
        # mask up to depth rather than the other way around.
        if mask.shape != depth.shape:
            import cv2
            mask = cv2.resize(mask, (depth.shape[1], depth.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        drivable, non_drivable = split_mask(mask, self.mask_threshold, self.mask_semantics)
        kw = dict(depth_scale=self.depth_scale, min_range=self.min_range,
                  max_range=self.max_range, stride=self.stride)
        clouds = {self.pub_drivable: backproject(drivable, depth, self.K, **kw)}
        if self.publish_non_drivable:
            clouds[self.pub_non_drivable] = backproject(non_drivable, depth, self.K, **kw)

        src = self.camera_frame or depth_msg.header.frame_id
        try:
            tr = self.tf_buffer.lookup_transform(
                self.target_frame, src, depth_msg.header.stamp,
                timeout=rclpy.duration.Duration(seconds=0.1))
        except TransformException as e:
            self.get_logger().warn(f"TF {src}->{self.target_frame}: {e}",
                                   throttle_duration_sec=2.0)
            return

        q = tr.transform.rotation
        t = tr.transform.translation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        t = np.array([t.x, t.y, t.z])
        # Empty clouds are published too: they keep the topic rate visible
        # (`ros2 topic hz`) and are a no-op for the costmap.
        for pub, pts in clouds.items():
            pts = (R @ pts.T).T + t if pts.shape[0] else pts
            pub.publish(self.to_cloud(pts.astype(np.float32),
                                      depth_msg.header.stamp, self.target_frame))

    @staticmethod
    def to_cloud(pts, stamp, frame_id):
        h = Header(); h.stamp = stamp; h.frame_id = frame_id
        msg = PointCloud2()
        msg.header = h
        msg.height = 1
        msg.width = pts.shape[0]
        msg.fields = [
            PointField(name='x', offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8,  datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * pts.shape[0]
        msg.is_dense = True
        msg.data = pts.tobytes()
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = ProjectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
