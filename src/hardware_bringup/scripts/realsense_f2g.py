#!/usr/bin/env python3
"""One physical RealSense view: box-prompted SAM masks and asynchronous F2G poses."""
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

from realsense_f2g_data import OBJECTS, RgbdRectifier, display_preview, infer_frame, transform_matrix
from stable_pose_override import StablePoseOverrides


WINDOW = 'RealSense | SAM + F2G'
COLORS = ((40, 180, 255), (255, 220, 40))


class RealSenseF2G(Node):
    def __init__(self):
        super().__init__('realsense_f2g')
        for name, value in [('display', True), ('camera_boxes', [0]*8), ('rate_hz', 15.),
                            ('max_request_hz', 5.), ('http_timeout', 2.),
                            ('checkpoint', str(Path(os.environ.get('SAM2_ROOT', str(Path.home()/'sam2_home')))
                                               /'checkpoints/sam2.1_hiera_small.pt'))]:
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
        if len(values) != 8 or any(value < 0 for value in values):
            raise ValueError('camera_boxes must be cup XYWH then infuser XYWH')
        self.boxes = [np.array([x, y, x+w, y+h], dtype=np.float32) if w and h else None
                      for x, y, w, h in np.asarray(values).reshape(2, 4)] if any(values) else None
        if not self.display and self.boxes is None:
            raise ValueError('Headless SAM requires camera_boxes')
        sys.path.insert(0, str(Path(get_package_prefix('sam2_segmentation'))/'lib/sam2_segmentation'))
        sys.path.insert(0, get_package_share_directory('f2g'))
        from sam2_video_stream import Sam2VideoStream
        from sam2.build_sam import build_sam2_video_predictor
        from realsense_object_tracker.geometry import CentreTrack, masked_points
        import isaac_f2g_live
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('SAM needs CUDA; use the sam2_home virtual environment')
        torch.set_num_threads(4)
        self.torch, self.api, self.masked_points = torch, isaac_f2g_live, masked_points
        self.get_logger().info('Loading SAM 2.1 Small for the physical RealSense camera...')
        self.predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',
            str(Path(self.get_parameter('checkpoint').value).expanduser()), device='cuda', vos_optimized=False)
        self.tracker = Sam2VideoStream(self.predictor)
        self.centres = {name: CentreTrack(.12, .6, .20) for name in OBJECTS}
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
        self.overrides = StablePoseOverrides(self)
        self.surfaces = {name: [self.create_publisher(kind, f'/object_tracker/{name}/{suffix}', 1)
            for kind, suffix in [(PointCloud2, 'points'), (PoseStamped, 'pose'), (Marker, 'centre_marker'),
                                 (String, 'status')]] for name in OBJECTS}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='real-f2g-http')
        self.future = None
        self.sequence = self.generation = 0
        self.calibration_ready = True
        self.last_request = self.last_frame = self.last_preview_time = self.last_notice = 0.
        self.preview = None
        self.preview_context = None
        self.shape = None
        self.server_ready = False
        self.get_logger().info('Waiting for calibrated RGB-D. Draw cup, then infuser. R redraws; Q hides preview.')

    def calibration(self, message):
        ready = message.data == 'ready'
        if self.calibration_ready and not ready:
            self.generation += 1
            self.pending = None
            self.preview = None
            self.preview_context = None
            self.overrides.clear()
        self.calibration_ready = ready

    def receive(self, rgb, depth, info):
        if self.calibration_ready:
            self.pending = (rgb, depth, info)

    def select_boxes(self, rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        boxes = []
        for name in OBJECTS:
            preview = bgr.copy()
            cv2.putText(preview, f'{name}: draw box, Enter accepts, C skips', (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
            cv2.imshow(WINDOW, preview)
            x, y, w, h = cv2.selectROI(WINDOW, preview, False, False)
            boxes.append(np.array([x, y, x+w, y+h], dtype=np.float32) if w and h else None)
        self.get_logger().info('SAM boxes selected. Waiting for the separate F2G server if it is not READY yet.')
        return boxes

    def publish_surfaces(self, frame, masks):
        header = Header(frame_id='world')
        header.stamp.sec, header.stamp.nanosec = frame['stamp']['sec'], frame['stamp']['nanosec']
        stamp = header.stamp.sec+header.stamp.nanosec*1e-9
        for name, mask, color in zip(OBJECTS, masks, COLORS):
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
            if generation != self.generation or not self.calibration_ready or time.monotonic()-created > 2.:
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
                self.get_logger().warning(f'F2G unavailable; SAM continues, retrying: {exc}')
                self.last_notice = time.monotonic()

    def process(self):
        self.poll_result()
        item, self.pending = self.pending, None
        if item is None or not self.calibration_ready:
            return
        rgb, depth, info = item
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
        with self.torch.autocast('cuda', dtype=self.torch.bfloat16):
            masks = self.tracker.process(frame['rgb'], self.boxes)
        age = (self.get_clock().now()-Time.from_msg(rgb.header.stamp)).nanoseconds/1e9
        if age > .6:
            return  # Selection may take seconds; initialize SAM but do not publish an old capture.
        self.publish_surfaces(frame, masks)
        now = time.monotonic()
        if self.future is None and now-self.last_request >= self.request_interval:
            request_masks = masks.copy()
            self.future = self.pool.submit(infer_frame, self.api, frame, request_masks, self.timeout)
            self.request_metadata = (self.generation, now, frame, request_masks)
            self.last_request = now
        if self.display:
            preview = cv2.cvtColor(frame['rgb'], cv2.COLOR_RGB2BGR)
            overlay = preview.copy()
            for mask, color in zip(masks, COLORS):
                overlay[mask] = color
            preview = cv2.addWeighted(preview, .65, overlay, .35, 0)
            stable = False
            if self.preview_context is not None and now-self.last_preview_time < 2.:
                result, capture, capture_masks = self.preview_context
                boxes, stable = display_preview(self.api, capture, capture_masks, result, self.overrides,
                                               self.get_clock().now().nanoseconds/1e9)
                if boxes is not None:
                    preview = boxes  # Both raw and stabilised boxes use their exact captured RGB.
            label = 'F2G connected' if self.server_ready else 'Waiting for F2G server; SAM is tracking'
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
            for _ in range(16):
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
