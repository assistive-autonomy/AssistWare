"""Latest-frame CUDA segmentation with acquisition-time world transforms."""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rclpy.duration import Duration
from rclpy.time import Time
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header, Float64MultiArray, MultiArrayDimension, String
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
from message_filters import Subscriber, ApproximateTimeSynchronizer
from tf2_ros import Buffer, TransformListener
from ultralytics import YOLO
import torch
from .geometry import masked_points, transform_points, CentreTrack
from .model_config import validate_model_path


class Tracker(Node):
    def __init__(self):
        super().__init__('object_tracker')
        defaults = dict(target='tea_cup', cup_weights=str(Path.home()/'ros2_ws/yolo26n-seg.pt'),
                        infuser_weights=str(Path.home()/'ros2_ws/models/tea_infuser_yoloe.pt'),
                        infuser_class='tea_infuser', rgb_topic='/camera/camera/color/image_raw',
                        depth_topic='/camera/camera/aligned_depth_to_color/image_raw',
                        info_topic='/camera/camera/color/camera_info', world_frame='world',
                        device='0', imgsz=640, confidence=0.4, max_det=8,
                        sync_slop=0.035, max_age=0.25, depth_stride=2, min_points=40,
                        min_depth=0.15, max_depth=3.0, erosion=3,
                        smoothing_tau=0.12, lost_timeout=0.6, association_gate=0.20)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}
        validate_model_path(self.p['target'], self.p['cup_weights'], self.p['infuser_weights'])
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: use the .venv_yolo interpreter')
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        if self.p['depth_stride'] < 1 or self.p['min_points'] < 3 or self.p['lost_timeout'] <= 0 or self.p['smoothing_tau'] < 0:
            raise ValueError('Invalid depth sampling or tracking parameters')
        self.models = {}
        self.load_model(self.p['target'])
        self.add_on_set_parameters_callback(self.parameters_changed)
        self.track = CentreTrack(self.p['smoothing_tau'], self.p['lost_timeout'], self.p['association_gate'])
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.cloud_pub = self.create_publisher(PointCloud2, '~/points', 1)
        self.pose_pub = self.create_publisher(PoseStamped, '~/pose', 1)
        self.vector_pub = self.create_publisher(Float64MultiArray, '~/xyz_pitch_roll_yaw', 1)
        self.marker_pub = self.create_publisher(Marker, '~/centre_marker', 1)
        self.status_pub = self.create_publisher(String, '~/status', 1)
        self.metrics_pub = self.create_publisher(String, '~/metrics', 1)
        self.lock = threading.Lock()
        self.pending = None
        self.last_sync = None
        self.input_seen = {}
        self.reason = 'waiting_for_inputs'
        self.last_notice = 0.0
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.subs = [Subscriber(self, typ, self.p[key], qos_profile=qos_profile_sensor_data)
                     for typ, key in [(Image, 'rgb_topic'), (Image, 'depth_topic'), (CameraInfo, 'info_topic')]]
        for sub, key in zip(self.subs, ('rgb_topic', 'depth_topic', 'info_topic')):
            sub.registerCallback(self.note_input, key)
        self.sync = ApproximateTimeSynchronizer(self.subs, queue_size=5, slop=self.p['sync_slop'])
        self.sync.registerCallback(self.receive)
        self.last_success = None
        self.stale_cleared = False
        self.processed = self.published = self.overwritten = 0
        self.window = time.perf_counter()
        self.latencies = []
        self.last_processing_ms = 0.0
        self.create_timer(0.1, self.watchdog)
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def load_model(self, target):
        if target in self.models:
            return self.models[target]
        weights = validate_model_path(target, self.p['cup_weights'], self.p['infuser_weights'])
        model = YOLO(str(weights))
        if model.task != 'segment':
            raise ValueError('Weights must be instance segmentation weights')
        name = 'cup' if target == 'tea_cup' else self.p['infuser_class']
        ids = [int(i) for i, label in model.names.items() if label == name]
        if len(ids) != 1:
            raise ValueError(f'Class {name!r} not found uniquely in {model.names}')
        model.predict(np.zeros((480, 640, 3), np.uint8), device=self.p['device'],
                      imgsz=self.p['imgsz'], quantize=16, verbose=False, classes=ids)
        self.get_logger().info(f'Loaded {target} segmentation: {weights}, class {name!r}, CUDA {self.p["device"]}')
        self.models[target] = (model, ids)
        return model, ids

    def parameters_changed(self, params):
        # Model construction stays out of the executor; choose infuser at launch.
        for param in params:
            if param.name == 'target' and param.value in self.models:
                continue
            return SetParametersResult(successful=False, reason='Parameters are startup-only; relaunch for a new target/configuration')
        return SetParametersResult(successful=True)

    def note_input(self, msg, key):
        self.input_seen[key] = time.monotonic()

    def receive(self, rgb, depth, info):
        self.last_sync = time.monotonic()
        with self.lock:
            if self.pending is not None:
                self.overwritten += 1
            self.pending = (rgb, depth, info)
        self.wake.set()

    @staticmethod
    def image_array(msg, dtype, channels=1):
        dtype = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
        shape = (msg.height, msg.width, channels) if channels > 1 else (msg.height, msg.width)
        strides = (msg.step, dtype.itemsize*channels, dtype.itemsize) if channels > 1 else (msg.step, dtype.itemsize)
        return np.ndarray(shape, dtype=dtype, buffer=msg.data, strides=strides)

    def run(self):
        while not self.stop.is_set():
            self.wake.wait(0.1)
            self.wake.clear()
            with self.lock:
                item, self.pending = self.pending, None
            if item is None:
                continue
            start = time.perf_counter()
            try:
                self.process(*item)
            except Exception as exc:
                self.reason = 'error: '+str(exc)
                self.get_logger().warning(str(exc), throttle_duration_sec=3.0)
            self.last_processing_ms = (time.perf_counter()-start)*1000
            self.processed += 1

    def process(self, rgb, depth_msg, info):
        stamp = Time.from_msg(rgb.header.stamp)
        age = (self.get_clock().now()-stamp).nanoseconds/1e9
        if age < -0.05 or age > self.p['max_age']:
            self.reason = f'stale_or_future_frame: age={age:.3f}s'
            return
        if rgb.encoding not in ('rgb8', 'bgr8'):
            raise ValueError(f'Unsupported RGB encoding {rgb.encoding}')
        if depth_msg.encoding not in ('16UC1', '32FC1'):
            raise ValueError(f'Unsupported depth encoding {depth_msg.encoding}')
        if (rgb.width, rgb.height) != (depth_msg.width, depth_msg.height) or (info.width, info.height) != (rgb.width, rgb.height):
            raise ValueError('RGB, aligned depth and intrinsics dimensions must match')
        if not (rgb.header.frame_id == depth_msg.header.frame_id == info.header.frame_id):
            raise ValueError('Use color-aligned depth and color CameraInfo with matching optical frames')
        if info.k[0] <= 0 or info.k[4] <= 0:
            raise ValueError('Invalid camera intrinsics')
        if any(abs(d) > 1e-5 for d in info.d) and info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
            raise ValueError('Unsupported distortion model: '+info.distortion_model)
        target = self.get_parameter('target').value
        model, ids = self.models[target]
        bgr = self.image_array(rgb, np.uint8, 3)
        if rgb.encoding == 'rgb8':
            bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
        result = model.predict(bgr, classes=ids, conf=self.p['confidence'], imgsz=self.p['imgsz'],
                               device=self.p['device'], quantize=16, retina_masks=True,
                               max_det=self.p['max_det'], verbose=False)[0]
        if result.masks is None:
            self.reason = 'no_target_detection'
            return
        depth = self.image_array(depth_msg, np.uint16 if depth_msg.encoding == '16UC1' else np.float32).astype(np.float32)
        if depth_msg.encoding == '16UC1':
            depth *= 0.001
        tf = self.buffer.lookup_transform(self.p['world_frame'], rgb.header.frame_id, stamp, timeout=Duration(seconds=0.02))
        t, q = tf.transform.translation, tf.transform.rotation
        masks = result.masks.data.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        candidates = []
        for i in np.argsort(-confidences):
            mask = masks[i].astype(np.uint8)
            if mask.shape != depth.shape:
                raise ValueError('Segmentation mask must match original image size')
            if self.p['erosion'] > 1:
                n = self.p['erosion']
                mask = cv2.erode(mask, np.ones((n, n), np.uint8))
            points = masked_points(depth, mask, info.k, self.p['depth_stride'], self.p['min_depth'], self.p['max_depth'], self.p['min_points'], info.d)
            if points is None:
                continue
            points = transform_points(points, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
            candidates.append((points, np.median(points, axis=0)))
        if not candidates:
            self.reason = 'insufficient_valid_target_depth'
            return
        seconds = stamp.nanoseconds/1e9
        active = self.track.stamp is not None and 0 < seconds-self.track.stamp <= self.p['lost_timeout']
        points, centre = min(candidates, key=lambda c: np.linalg.norm(c[1]-self.track.centre)) if active else candidates[0]
        centre = self.track.update(centre, seconds)
        if centre is None:
            self.reason = 'association_rejected'
            return
        # Never publish a result that became stale during inference.
        latency = (self.get_clock().now()-stamp).nanoseconds/1e9
        if latency > self.p['max_age']:
            self.reason = 'result_exceeded_max_age'
            return
        header = Header(stamp=rgb.header.stamp, frame_id=self.p['world_frame'])
        self.publish_cloud(header, points)
        pose = PoseStamped(header=header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, centre)
        # Identity is a message placeholder; no orientation is estimated.
        pose.pose.orientation.w = 1.0
        self.pose_pub.publish(pose)
        vector = Float64MultiArray()
        vector.layout.dim = [MultiArrayDimension(label='x_m,y_m,z_m,pitch_deg_unknown,roll_deg_unknown,yaw_deg_unknown', size=6, stride=6)]
        vector.data = [*map(float, centre), float('nan'), float('nan'), float('nan')]
        self.vector_pub.publish(vector)
        marker = Marker(header=header, ns='target_centre', id=0, type=Marker.SPHERE, action=Marker.ADD)
        marker.pose = pose.pose
        marker.scale.x = marker.scale.y = marker.scale.z = 0.025
        marker.color.a = 1.0
        if target == 'tea_cup':
            marker.color.r, marker.color.g, marker.color.b = 1.0, 0.47, 0.0
        else:
            marker.color.r, marker.color.g, marker.color.b = 0.0, 0.86, 1.0
        marker.lifetime = Duration(seconds=self.p['lost_timeout']).to_msg()
        self.marker_pub.publish(marker)
        self.reason = 'tracking'
        self.last_success = time.monotonic()
        self.stale_cleared = False
        self.published += 1
        self.latencies.append(latency*1000)

    def publish_cloud(self, header, points):
        points = np.ascontiguousarray(points, dtype='<f4')
        msg = PointCloud2(header=header, height=1, width=len(points), is_dense=True,
                          is_bigendian=False, point_step=12, row_step=12*len(points))
        msg.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                      for i, name in enumerate(('x', 'y', 'z'))]
        msg.data = points.tobytes()
        self.cloud_pub.publish(msg)

    def watchdog(self):
        fresh = self.last_success is not None and time.monotonic()-self.last_success < self.p['lost_timeout']
        self.status_pub.publish(String(data='tracking' if fresh else 'lost'))
        if not fresh and not self.stale_cleared:
            header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.p['world_frame'])
            self.publish_cloud(header, np.empty((0, 3), np.float32))
            self.marker_pub.publish(Marker(header=header, ns='target_centre', id=0, action=Marker.DELETE))
            self.stale_cleared = True
        now = time.monotonic()
        if now-self.last_notice >= 5.0:
            self.last_notice = now
            missing = [self.p[key] for key in ('rgb_topic', 'depth_topic', 'info_topic')
                       if now-self.input_seen.get(key, 0.0) > 2.0]
            if missing:
                absent = [topic for topic in missing if self.count_publishers(topic) == 0]
                self.reason = 'waiting_for_inputs'
                self.get_logger().warning(
                    'No recent input on: '+', '.join(missing)+
                    ('. No publishers: '+', '.join(absent) if absent else '')+
                    '. Keep realsense_world_viz world_cloud.launch.py running in another terminal.')
            elif self.last_sync is None or now-self.last_sync > 2.0:
                self.reason = 'waiting_for_synchronization'
                self.get_logger().warning('Inputs received but no synchronized RGB/depth/CameraInfo set; check timestamps and sync_slop.')
            elif not fresh:
                self.get_logger().warning('No current target pose: '+self.reason)
        elapsed = time.perf_counter()-self.window
        if elapsed >= 2:
            metrics = dict(state=self.reason, processed_fps=round(self.processed/elapsed, 2), output_fps=round(self.published/elapsed, 2),
                           processing_ms=round(self.last_processing_ms, 2), overwritten=self.overwritten,
                           latency_p50_ms=float(np.median(self.latencies)) if self.latencies else None,
                           latency_p95_ms=float(np.percentile(self.latencies, 95)) if self.latencies else None)
            self.metrics_pub.publish(String(data=json.dumps(metrics)))
            self.get_logger().info(json.dumps(metrics))
            self.window = time.perf_counter()
            self.processed = self.published = self.overwritten = 0
            self.latencies.clear()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Tracker()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        if rclpy.ok():
            rclpy.logging.get_logger('object_tracker').error('Tracker stopped: '+str(exc))
            return 2
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
