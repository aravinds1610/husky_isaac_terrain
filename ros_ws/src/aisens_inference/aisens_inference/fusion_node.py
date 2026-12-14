"""
fusion_node -- camera + radar + LiDAR floor segmentation (model D of the thesis) as a ROS 2 node.

The model code is the husky-bot repository's core/ (commit b9c336f), installed with this package, and
the network is built from the run's own config_used.py, so inference matches training. Preprocessing reuses the training
dataloader (create_lidar_np_array / create_radar_np_array / calibration.rectify_lidar).

Inputs (the topics and frames the training data was recorded from):
  image  /oak/rgb/image_raw (sensor_msgs/Image) or .../compressed, auto-detected. Any resolution with
         the 16:10 aspect of the calibration (640 x 400, 768 x 480, ...).
  lidar  /cloud_registered_body (FAST-LIO, frame "body"), messages of the last 0.5 s accumulated
  radar  /off_highway_premium_radar_driver/locations, messages of the last 0.5 s accumulated, used in
         the frame the driver publishes (no TF), as the training data
A sensor without data in the window is passed as zeros (= sensor off), which the model was trained for.

Outputs:
  mask_topic     (default /perception/mask)     sensor_msgs/Image mono8, 255 = drivable floor,
                 same size and header (stamp, frame_id) as the camera image
  prob_topic     (default /aisens/floor_prob)   mono8, floor probability x 255 (empty string = off)
  overlay_topic  (default /aisens/overlay)      bgr8, image with the mask in green (empty string = off)

Run: ros2 launch aisens_inference fusion_node.launch.py
"""
import collections
import importlib.util
import os
import sys
import threading
import time

import cv2
from ament_index_python.packages import get_package_share_directory
import numpy as np
from numpy.lib import recfunctions
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
from sensor_msgs.msg import Image, CompressedImage, PointCloud2
import sensor_msgs_py.point_cloud2 as pc2

DEFAULT_MODEL_DIR = os.path.expanduser('~/husky_nav_ws/src/percpetion_model')


def load_aisens(core_path, model_dir):
    """Import the husky-bot model code with the run's config_used.py as `config`."""
    cfg_path = os.path.join(model_dir, 'config_used.py')
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f'{cfg_path} not found')
    sys.path.insert(0, core_path)
    spec = importlib.util.spec_from_file_location('config', cfg_path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    sys.modules['config'] = cfg
    import torch  # noqa: E402  (after config, the model modules read it at import time)
    import calibration  # noqa: E402
    from dataloader import create_lidar_np_array, create_radar_np_array  # noqa: E402
    import model.encoders.RGB_encoder as rgb_encoder  # noqa: E402
    # Build DeepLabV3 without downloading ImageNet / COCO weights: every weight comes from model.pth,
    # so the robot needs no internet access and no torchvision cache.
    _deeplab = rgb_encoder.deeplabv3_resnet50
    rgb_encoder.deeplabv3_resnet50 = lambda *a, **k: _deeplab(weights=None, weights_backbone=None)
    from model.AISENS_model import SegmentationModel  # noqa: E402
    return cfg, torch, calibration, create_lidar_np_array, create_radar_np_array, SegmentationModel


def cloud_to_array(msg):
    """PointCloud2 -> (N, F) float32 array, columns in the order of msg.fields (as the saved .npy)."""
    if msg.width * msg.height == 0:
        return np.zeros((0, len(msg.fields)), dtype=np.float32)
    # Not read_points_numpy: it refuses clouds with mixed field types, which would skip every frame
    names = [f.name for f in msg.fields]
    return recfunctions.structured_to_unstructured(
        pc2.read_points(msg, field_names=names, skip_nans=False), dtype=np.float32)


def image_to_bgr(msg):
    """sensor_msgs/Image -> BGR uint8 without cv_bridge."""
    ch = {'bgr8': 3, 'rgb8': 3, 'bgra8': 4, 'rgba8': 4, 'mono8': 1}.get(msg.encoding)
    if ch is None:
        raise ValueError(f'unsupported image encoding {msg.encoding}')
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    img = img.reshape(msg.height, msg.width, ch)
    conv = {'rgb8': cv2.COLOR_RGB2BGR, 'bgra8': cv2.COLOR_BGRA2BGR, 'rgba8': cv2.COLOR_RGBA2BGR,
            'mono8': cv2.COLOR_GRAY2BGR}.get(msg.encoding)
    return cv2.cvtColor(img, conv) if conv is not None else img.copy()


def make_image(array, header, encoding):
    msg = Image()
    msg.header = header
    msg.height, msg.width = array.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = msg.width * (array.shape[2] if array.ndim == 3 else 1)
    msg.data = np.ascontiguousarray(array).tobytes()
    return msg


class FusionNode(Node):
    def __init__(self):
        super().__init__('aisens_fusion_node')
        p = self.declare_parameter
        p('model_dir', DEFAULT_MODEL_DIR)
        p('core_path', os.path.join(get_package_share_directory('aisens_inference'), 'core'))
        p('device', 'cuda:0')
        p('threshold', 0.5)
        p('image_topic', '/oak/rgb/image_raw')
        p('lidar_topic', '/cloud_registered_body')
        p('radar_topic', '/off_highway_premium_radar_driver/locations')
        p('mask_topic', '/perception/mask')
        p('prob_topic', '/aisens/floor_prob')
        p('overlay_topic', '/aisens/overlay')
        p('use_lidar', True)
        p('use_radar', True)
        p('lidar_window_sec', 0.5)
        p('radar_window_sec', 0.5)
        p('max_sensor_delay_sec', 0.0)   # 0 = window (t - 0.5 s, t], as the training data was extracted
        p('sync_timeout_sec', 0.3)       # wait at most this long (wall time) for point clouds that cover a frame
        # Real robot: move each cloud from its recording period's mounting to the nominal one (period picked
        # by stamp). Simulation: the LiDAR sits at the nominal mounting already, and sim stamps (seconds
        # since start) would pick the Dec 2025 period, so set this false there.
        p('rectify_lidar', True)
        # Known LiDAR body -> camera optical transform (16 values, row-major 4x4). When set, every cloud is
        # moved into the nominal mounting the network was trained with (p' = T_nominal^-1 T p, as
        # rectify_lidar does per recording period) and rectify_lidar is ignored. The sim sets it from its URDF.
        p('lidar_to_cam', [0.0])
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        model_dir, core = g('model_dir'), g('core_path')
        (self.cfg, self.torch, self.calibration, self.make_lidar, self.make_radar,
         SegmentationModel) = load_aisens(core, model_dir)
        torch = self.torch
        self.device = torch.device(g('device') if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(os.path.join(model_dir, 'model.pth'), map_location='cpu', weights_only=True)
        self.model = SegmentationModel(lidar=True, radar=True, point_stats=ckpt.get('point_stats'))
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.to(self.device).eval()
        self.W, self.H = self.cfg.INPUT_IMAGE_WIDTH, self.cfg.INPUT_IMAGE_HEIGHT
        self.n_lidar, self.n_radar = self.cfg.LIDAR_PTS, self.cfg.RADAR_PTS
        self.calib_aspect = self.cfg.CAM_K_IMAGE_SIZE[0] / self.cfg.CAM_K_IMAGE_SIZE[1]
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.get_logger().info(f'Model D loaded from {model_dir} (best val IoU {ckpt.get("val_iou", float("nan")):.3f}) '
                               f'on {self.device}')

        self.threshold = float(g('threshold'))
        self.use_lidar, self.use_radar = bool(g('use_lidar')), bool(g('use_radar'))
        self.lidar_win, self.radar_win = float(g('lidar_window_sec')), float(g('radar_window_sec'))
        self.max_delay = float(g('max_sensor_delay_sec'))
        self.sync_timeout = float(g('sync_timeout_sec'))
        self.rectify = bool(g('rectify_lidar'))
        l2c = list(g('lidar_to_cam'))
        self.lidar_fix = None
        if len(l2c) == 16:
            self.lidar_fix = np.linalg.inv(self.calibration.lidar_nominal_to_cam()) @ np.array(l2c, float).reshape(4, 4)
            self.get_logger().info(f'LiDAR moved into the nominal mounting by a fixed transform '
                                   f'(shift {np.linalg.norm(self.lidar_fix[:3, 3]):.3f} m)')
        elif len(l2c) != 1:
            raise ValueError(f'lidar_to_cam needs 16 values, got {len(l2c)}')
        self.pending = None  # (bgr, header, wall time received): newest frame waiting for its point clouds
        self.lock = threading.Lock()
        self.lidar_buf = collections.deque(maxlen=100)
        self.radar_buf = collections.deque(maxlen=200)
        self.busy = False
        self.aspect_warned = False

        self.pub_mask = self.create_publisher(Image, g('mask_topic'), 10)
        self.pub_prob = self.create_publisher(Image, g('prob_topic'), 10) if g('prob_topic') else None
        self.pub_overlay = self.create_publisher(Image, g('overlay_topic'), 10) if g('overlay_topic') else None
        # Point clouds and images in separate callback groups (multi-threaded executor), so the
        # point buffers keep filling while a frame is being processed.
        self.cb_points = MutuallyExclusiveCallbackGroup()
        self.cb_image = MutuallyExclusiveCallbackGroup()
        self.last_image_stamp = None
        if self.use_lidar:
            self.subscribe_both(PointCloud2, g('lidar_topic'), self.on_lidar, self.cb_points, 10)
        if self.use_radar:
            self.subscribe_both(PointCloud2, g('radar_topic'), self.on_radar, self.cb_points, 10)
        self.image_topic = g('image_topic')
        self.image_sub = None
        self.probe = self.create_timer(1.0, self.subscribe_image)
        self.create_timer(0.02, self.try_process, callback_group=self.cb_image)
        self.probes = 0
        self.get_logger().info(f'Publishing the floor mask on {g("mask_topic")}')

    # ------------------------------------------------------------------ subscriptions
    def subscribe_both(self, msg_type, topic, cb, group, depth):
        """Subscribe with reliable and with best-effort QoS, so publishers of either kind are received
        (a reliable subscription does not match a best-effort publisher, and best-effort reception of
        large messages from a reliable publisher drops many of them). Duplicates are removed by stamp."""
        for rel in (ReliabilityPolicy.RELIABLE, ReliabilityPolicy.BEST_EFFORT):
            self.create_subscription(msg_type, topic, cb, QoSProfile(depth=depth, reliability=rel,
                                     history=HistoryPolicy.KEEP_LAST), callback_group=group)

    def subscribe_image(self):
        topics = dict(self.get_topic_names_and_types())
        comp = self.image_topic.rstrip('/') + '/compressed'
        self.probes += 1
        if self.image_topic in topics or (self.probes >= 10 and comp not in topics):
            self.subscribe_both(Image, self.image_topic, self.on_image, self.cb_image, 1)
            self.image_sub = self.image_topic
            self.get_logger().info(f'Image: {self.image_topic}')
        elif comp in topics:
            self.subscribe_both(CompressedImage, comp, self.on_compressed, self.cb_image, 1)
            self.image_sub = comp
            self.get_logger().info(f'Image: {comp}')
        else:
            return
        self.probe.cancel()

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_lidar(self, msg):
        self.store(self.lidar_buf, msg)

    def on_radar(self, msg):
        self.store(self.radar_buf, msg)

    def store(self, buf, msg):
        t = self.stamp(msg)
        with self.lock:
            if any(ts == t for ts, _ in list(buf)[-5:]):  # same message via the second QoS
                return
            buf.append((t, msg))

    def new_image(self, msg):
        t = self.stamp(msg)
        if t == self.last_image_stamp:
            return False
        self.last_image_stamp = t
        return True

    def on_image(self, msg):
        if self.new_image(msg):
            self.pending = (image_to_bgr(msg), msg.header, self.wait_start())  # newer frames replace older ones

    def on_compressed(self, msg):
        if not self.new_image(msg):
            return
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            self.pending = (img, msg.header, self.wait_start())

    def wait_start(self):
        """Wall time the node began waiting for a frame's point clouds. A newer frame that replaces a waiting
        one keeps the old start: restarting it let frames arriving faster than sync_timeout (sim at 0.4x real
        time, 0.23 s per frame) starve the node whenever the clouds lag the newest frame (one mask a minute)."""
        pending = self.pending
        return pending[2] if pending is not None else time.time()

    def covered(self, buf, t):
        """True once a message stamped at or after the frame has arrived (the window is complete)."""
        return bool(buf) and buf[-1][0] >= t

    def try_process(self):
        """Process the newest frame once its LiDAR / radar windows are complete, or after sync_timeout."""
        if self.pending is None or self.busy:
            return
        bgr, header, received = self.pending
        t = header.stamp.sec + header.stamp.nanosec * 1e-9
        with self.lock:
            ready = ((not self.use_lidar or self.covered(self.lidar_buf, t)) and
                     (not self.use_radar or self.covered(self.radar_buf, t)))
        if ready or time.time() - received > self.sync_timeout:
            self.pending = None
            self.process(bgr, header)

    # ------------------------------------------------------------------ preprocessing (as in training)
    def window(self, buf, t, win):
        msgs = [m for ts, m in buf if t - win < ts <= t + self.max_delay]
        if not msgs:
            return None
        return np.concatenate([cloud_to_array(m) for m in msgs], axis=0)  # oldest first, as saved

    def preprocess_image(self, bgr):
        h, w = bgr.shape[:2]
        if not self.aspect_warned and abs(w / h - self.calib_aspect) > 0.02:
            self.get_logger().warn(f'Image aspect {w}x{h} differs from the calibration '
                                   f'({self.cfg.CAM_K_IMAGE_SIZE}); point projections will be off')
            self.aspect_warned = True
        from PIL import Image as PILImage
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = np.asarray(PILImage.fromarray(rgb).resize((self.W, self.H), PILImage.BILINEAR), dtype=np.float32)
        x = (rgb / 255.0 - self.mean) / self.std
        return self.torch.from_numpy(x.transpose(2, 0, 1)[None].copy())

    def process(self, bgr, header):
        if self.busy:
            return
        self.busy = True
        try:
            t_start = time.time()
            t = header.stamp.sec + header.stamp.nanosec * 1e-9
            with self.lock:
                lid = self.window(self.lidar_buf, t, self.lidar_win) if self.use_lidar else None
                rad = self.window(self.radar_buf, t, self.radar_win) if self.use_radar else None
            if lid is not None:
                if self.lidar_fix is not None:
                    lid = lid.copy()
                    lid[:, :3] = lid[:, :3] @ self.lidar_fix[:3, :3].T + self.lidar_fix[:3, 3]
                elif self.rectify:
                    lid = self.calibration.rectify_lidar(lid, t)
                lid = self.make_lidar(lid, num_points=self.n_lidar)
            else:
                lid = np.zeros((4, self.n_lidar), dtype=np.float32)
                if self.use_lidar:
                    last = self.lidar_buf[-1][0] if self.lidar_buf else None
                    self.get_logger().warn(f'No LiDAR in the window: running without LiDAR (buffer {len(self.lidar_buf)}, '
                                           f'last stamp {last}, image stamp {t:.3f})', throttle_duration_sec=5)
            if rad is not None:
                rad = self.make_radar(rad, num_points=self.n_radar)
            else:
                rad = np.zeros((5, self.n_radar), dtype=np.float32)
                if self.use_radar:
                    self.get_logger().warn('No radar in the window: running without radar', throttle_duration_sec=5)
            torch = self.torch
            t_pre = time.time() - t_start
            t0 = time.time()
            with torch.no_grad():
                x = self.preprocess_image(bgr).to(self.device)
                logits = self.model(x, lidar=torch.from_numpy(lid)[None].to(self.device),
                                    radar=torch.from_numpy(rad)[None].to(self.device))
                prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
            dt = time.time() - t0
            h, w = bgr.shape[:2]
            prob_full = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = np.where(prob_full > self.threshold, 255, 0).astype(np.uint8)
            self.pub_mask.publish(make_image(mask, header, 'mono8'))
            if self.pub_prob is not None:
                self.pub_prob.publish(make_image((prob_full * 255).astype(np.uint8), header, 'mono8'))
            if self.pub_overlay is not None:
                over = bgr.copy()
                over[mask > 0] = (0.5 * over[mask > 0] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
                self.pub_overlay.publish(make_image(over, header, 'bgr8'))
            self.get_logger().info(f'points {t_pre * 1000:.0f} ms + model {dt * 1000:.0f} ms, floor {100 * (mask > 0).mean():.0f} % '
                                   f'(LiDAR pts {int((lid[:3] != 0).any(0).sum())}, '
                                   f'radar pts {int((rad[:3] != 0).any(0).sum())})', throttle_duration_sec=5)
        except Exception as e:  # keep the node alive on a bad frame
            self.get_logger().error(f'frame skipped: {e}', throttle_duration_sec=5)
        finally:
            self.busy = False


def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
