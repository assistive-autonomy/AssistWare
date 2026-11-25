#!/usr/bin/env python3
"""One physical RealSense view: manual box prompts, SAM/YOLO masks and asynchronous F2G poses."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker
from realsense_object_tracker.object_config import colors_for, load_objects

from realsense_f2g_data import OBJECTS, RgbdRectifier, display_preview, infer_frame, transform_matrix
from stable_pose_override import StablePoseOverrides


WINDOW = 'RealSense | Masks + F2G'


class MaskTracker:
    """One physical camera, reusing the existing SAM and visual-prompt YOLO backends."""

    def __init__(self, segmenter, checkpoint, yolo_model, objects=OBJECTS):
        if segmenter not in ('sam', 'yolo'):
            raise ValueError('segmenter must be sam or yolo')
        self.segmenter = segmenter
        package = 'sam2_segmentation' if segmenter == 'sam' else 'yolo_segmentation'
        sys.path.insert(0, str(Path(get_package_prefix(package)) / 'lib' / package))
        if segmenter == 'sam':
            import torch
            from sam2_video_stream import Sam2VideoStream
            from sam2.build_sam import build_sam2_video_predictor
            if not torch.cuda.is_available():
                raise RuntimeError('SAM needs CUDA; use the sam2_home virtual environment')
            torch.set_num_threads(4)
            self.torch = torch
            predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',
                str(Path(checkpoint).expanduser()), device='cuda', vos_optimized=False)
            self.backend = Sam2VideoStream(predictor)
        else:
            from yolo_model import YoloMasks
            path = Path(yolo_model).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f'YOLO visual-prompt model not found: {path}')
            self.backend = YoloMasks(path, objects=objects)

    def process(self, rgb, boxes):
        if self.segmenter == 'sam':
            with self.torch.autocast('cuda', dtype=self.torch.bfloat16):
                return self.backend.process(rgb, boxes)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if 'camera' not in self.backend.profiles:
            self.backend.initialize('camera', bgr, boxes)
        return self.backend.predict('camera', bgr)

    def reset(self):
        self.backend.reset()


class RealSenseF2G(Node):
    def __init__(self, **kwargs):
        super().__init__('realsense_f2g', **kwargs)
        self.objects = load_objects(self.declare_parameter('objects_file', '').value)
        self.colors = colors_for(self.objects)
        for name, value in [('segmenter', 'sam'), ('display', True),
                            ('camera_boxes', [0]*(4*len(self.objects))), ('rate_hz', 15.),
                            ('max_request_hz', 5.), ('http_timeout', 2.),
                            ('checkpoint', str(Path(os.environ.get('SAM2_ROOT', str(Path.home()/'sam2_home')))
                                               /'checkpoints/sam2.1_hiera_small.pt')),
                            ('yolo_model', str(Path(os.environ.get('YOLO_ROOT', str(Path.home()/'yolo_home')))
                                               /'checkpoints/yoloe-26m-seg.pt'))]:
            self.declare_parameter(name, value)
        self.display = self.get_parameter('display').value
        self.rate = float(self.get_parameter('rate_hz').value)
        request_hz = float(self.get_parameter('max_request_hz').value)
        self.timeout = float(self.get_parameter('http_timeout').value)
        if not np.isfinite([self.rate, request_hz, self.timeout]).all() or not (
                0 < self.rate <= 60 and 0 < request_hz <= 60 and 0 < self.timeout <= 10):
            raise ValueError('Use positive rate, request frequency and bounded HTTP timeout')
        self.request_interval = 1/request_hz
        values = self.get_parameter('camera_boxes').value
        if len(values) != 4*len(self.objects) or any(value < 0 for value in values):
            raise ValueError('camera_boxes must provide XYWH for each configured object')
        self.boxes = [np.array([x, y, x+w, y+h], dtype=np.float32) if w and h else None
                      for x, y, w, h in np.asarray(values).reshape(len(self.objects), 4)] if any(values) else None
        if not self.display and self.boxes is None:
            raise ValueError('Headless segmentation requires camera_boxes')
        sys.path.insert(0, get_package_share_directory('f2g'))
        from realsense_object_tracker.geometry import CentreTrack, masked_points
        import isaac_f2g_live
        self.api, self.masked_points = isaac_f2g_live, masked_points
        self.segmenter = self.get_parameter('segmenter').value
        self.get_logger().info(f'Loading {self.segmenter.upper()} for the physical RealSense camera...')
        self.tracker = MaskTracker(self.segmenter, self.get_parameter('checkpoint').value,
                                  self.get_parameter('yolo_model').value, self.objects)
        self.centres = {name: CentreTrack(.12, .6, .20) for name in self.objects}
        self.rectifier, self.pending = RgbdRectifier(), None
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.subscriptions_sync = [Subscriber(self, kind, topic, qos_profile=qos_profile_sensor_data)
            for kind, topic in [(Image, '/camera/camera/color/image_raw'),
                               (Image, '/camera/camera/aligned_depth_to_color/image_raw'),
                               (CameraInfo, '/camera/camera/color/camera_info')]]
        self.sync = ApproximateTimeSynchronizer(self.subscriptions_sync, queue_size=3, slop=.035)
        self.sync.registerCallback(self.receive)
        self.create_subscription(String, '/hardware_bringup/calibration_status', self.calibration, 1)
        self.publisher = self.create_publisher(String, '/hardware_bringup/f2g/predictions', 1)
        self.overrides = StablePoseOverrides(self, objects=self.objects)
        self.surfaces = {name: [self.create_publisher(kind, f'/object_tracker/{name}/{suffix}', 1)
            for kind, suffix in [(PointCloud2, 'points'), (PoseStamped, 'pose'), (Marker, 'centre_marker'),
                                 (String, 'status')]] for name in self.objects}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='real-f2g-http')
        self.future = None
        self.sequence = self.generation = 0
        self.calibration_ready = True
        self.calibration_valid_after_ns = 0
        self.last_request = self.last_frame = self.last_preview_time = self.last_notice = 0.
        self.preview = None
        self.preview_context = None
        self.shape = None
        self.server_ready = False
        self.get_logger().info('Waiting for calibrated RGB-D. Draw '+', then '.join(self.objects)+
                               '. R redraws; Q hides preview.')

    def calibration(self, message):
        ready = message.data == 'ready'
        if ready != self.calibration_ready:
            self.calibration_valid_after_ns = self.get_clock().now().nanoseconds
        if self.calibration_ready and not ready:
            self.generation += 1
            self.pending = None
            self.preview = None
            self.preview_context = None
            self.overrides.clear()
            for centre in self.centres.values():
                centre.centre = centre.stamp = None
        self.calibration_ready = ready

    def receive(self, rgb, depth, info):
        if (self.calibration_ready
                and Time.from_msg(rgb.header.stamp).nanoseconds >= self.calibration_valid_after_ns):
            self.pending = (rgb, depth, info)

    def select_boxes(self, rgb):
        from realsense_object_tracker.manual_masks import select_boxes
        boxes = select_boxes(rgb, WINDOW, self.objects)
        self.get_logger().info('Boxes selected. Waiting for the separate F2G server if it is not READY yet.')
        return boxes

    def publish_surfaces(self, frame, masks):
        header = Header(frame_id='world')
        header.stamp.sec, header.stamp.nanosec = frame['stamp']['sec'], frame['stamp']['nanosec']
        stamp = header.stamp.sec+header.stamp.nanosec*1e-9
        for name, mask, color in zip(self.objects, masks, self.colors):
            mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            points = self.masked_points(frame['depth'], mask, frame['K'].ravel())
            cloud_pub, pose_pub, marker_pub, status_pub = self.surfaces[name]
            if points is not None:
                matrix = frame['T_world_optical']
                points = np.asarray(points @ matrix[:3, :3].T+matrix[:3, 3], dtype='<f4')
                centre = self.centres[name].update(np.median(points, axis=0), stamp)
            else:
                centre = None
                points = np.empty((0, 3), dtype='<f4')
            cloud = PointCloud2(header=header, height=1, width=len(points), is_dense=True,
                point_step=12, row_step=12*len(points), is_bigendian=False)
            cloud.fields = [PointField(name=axis, offset=i*4, datatype=7, count=1) for i, axis in enumerate('xyz')]
            cloud.data = points.tobytes()
            cloud_pub.publish(cloud)
            marker = Marker(header=header, ns=name, id=0, type=Marker.SPHERE,
                            action=Marker.ADD if centre is not None else Marker.DELETE)
            if centre is not None:
                pose = PoseStamped(header=header)
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, centre)
                pose.pose.orientation.w = 1.
                pose_pub.publish(pose)
                marker.pose = pose.pose
                marker.scale.x = marker.scale.y = marker.scale.z = .025
                marker.color.r, marker.color.g, marker.color.b = [float(value)/255 for value in color[::-1]]
                marker.color.a = 1.
                marker.lifetime.sec, marker.lifetime.nanosec = 0, 600000000
            marker_pub.publish(marker)
            status_pub.publish(String(data='tracking' if centre is not None else 'lost'))

    def poll_result(self):
        if self.future is None or not self.future.done():
            return
        future = self.future
        generation, created, *context = self.request_metadata
        self.future = None
        try:
            result, preview = future.result()
            stamp = result['stamp']
            age = self.get_clock().now().nanoseconds/1e9-stamp['sec']-stamp['nanosec']/1e9
            if (generation != self.generation or not self.calibration_ready
                    or time.monotonic()-created > 2. or not -.05 <= age <= 2.):
                return
            self.publisher.publish(String(data=json.dumps(result, allow_nan=False)))
            self.preview, self.last_preview_time = preview, time.monotonic()
            self.preview_context = (result, *context) if context else None
            if result['objects']:
                if not self.server_ready:
                    self.get_logger().info('F2G server connected; real-world 6D poses active.')
                self.server_ready = True
        except Exception as exc:
            self.server_ready = False
            if time.monotonic()-self.last_notice > 3:
                self.get_logger().warning(f'F2G unavailable; mask tracking continues, retrying: {exc}')
                self.last_notice = time.monotonic()

    def process(self):
        self.poll_result()
        item, self.pending = self.pending, None
        if item is None or not self.calibration_ready:
            return
        rgb, depth, info = item
        if Time.from_msg(rgb.header.stamp).nanoseconds < self.calibration_valid_after_ns:
            return
        age = (self.get_clock().now()-Time.from_msg(rgb.header.stamp)).nanoseconds/1e9
        if not -.05 <= age <= .5:
            return
        try:
            tf = self.buffer.lookup_transform('world', rgb.header.frame_id, Time.from_msg(rgb.header.stamp))
            self.sequence += 1
            frame = self.rectifier.capture(rgb, depth, info, transform_matrix(tf.transform), self.sequence)
        except (TransformException, ValueError) as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=3.)
            return
        shape = frame['rgb'].shape
        if self.shape is not None and shape != self.shape:
            if not self.display:
                raise RuntimeError('Image size changed; restart with boxes for the new image size')
            self.tracker.reset()
            self.boxes = None
            self.generation += 1
            self.preview_context = None
            self.overrides.clear()
        self.shape = shape
        if self.boxes is None:
            self.boxes = self.select_boxes(frame['rgb'])
        masks = self.tracker.process(frame['rgb'], self.boxes)
        if masks.shape != (len(self.objects), *frame['depth'].shape):
            raise ValueError('Segmenter masks must match every configured object and captured RGB-D image')
        age = (self.get_clock().now()-Time.from_msg(rgb.header.stamp)).nanoseconds/1e9
        if age > .6:
            return  # Selection may take seconds; initialize masks but do not publish an old capture.
        self.publish_surfaces(frame, masks)
        now = time.monotonic()
        if self.future is None and now-self.last_request >= self.request_interval:
            request_masks = masks.copy()
            self.future = self.pool.submit(infer_frame, self.api, frame, request_masks, self.timeout,
                                           self.objects, self.colors)
            self.request_metadata = (self.generation, now, frame, request_masks)
            self.last_request = now
        if self.display:
            preview = cv2.cvtColor(frame['rgb'], cv2.COLOR_RGB2BGR)
            overlay = preview.copy()
            for mask, color in zip(masks, self.colors):
                overlay[mask] = color
            preview = cv2.addWeighted(preview, .65, overlay, .35, 0)
            stable = False
            if self.preview_context is not None and now-self.last_preview_time < 2.:
                result, capture, capture_masks = self.preview_context
                now_s = self.get_clock().now().nanoseconds/1e9
                capture_age = now_s-capture['stamp']['sec']-capture['stamp']['nanosec']/1e9
                if -.05 <= capture_age <= 2.:
                    boxes, stable = display_preview(self.api, capture, capture_masks, result, self.overrides,
                                                   now_s, self.objects, self.colors)
                    if boxes is not None:
                        preview = boxes  # Both raw and stabilised boxes use their exact captured RGB.
            label = 'F2G connected' if self.server_ready else 'Waiting for F2G server; masks are tracking'
            if self.server_ready:
                label = 'Localisation poses' if stable else 'F2G raw poses'
            cv2.putText(preview, label+' | R: redraw, Q: hide', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1)
            cv2.imshow(WINDOW, preview)

    def preview_closed(self):
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def hide_preview(self):
        self.display = False
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass  # The window manager may already have destroyed it.

    def close(self):
        if self.future is not None:
            self.future.cancel()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.overrides.close()
        if self.display:
            self.hide_preview()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RealSenseF2G()
        if node.display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 720)
        while rclpy.ok():
            started = time.monotonic()
            # Catch up after box selection or slow inference before taking the newest RGB-D frame.
            for _ in range(128):
                rclpy.spin_once(node, timeout_sec=0)
            node.process()
            if node.display:
                key = cv2.waitKey(1) & 255
                if key in (ord('r'), ord('R')):
                    node.boxes = None
                    node.tracker.reset()
                    node.preview = None
                    node.preview_context = None
                    node.overrides.clear()
                    node.generation += 1
                elif key in (ord('q'), ord('Q')) or node.preview_closed():
                    node.hide_preview()
            remaining = 1/node.rate-(time.monotonic()-started)
            if remaining > 0:
                time.sleep(remaining)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
