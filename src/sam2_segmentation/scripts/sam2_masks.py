#!/usr/bin/env python3
"""Two-camera, two-object SAM 2.1 Small video tracking."""
from pathlib import Path
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
import torch
from sam2.build_sam import build_sam2_video_predictor
from sam2_video_stream import Sam2VideoStream


OBJECTS = ('tea_cup', 'tea_infuser')
CAMERAS = ('camera', 'clair')
COLORS = ((40, 220, 255), (255, 100, 220))


def roi_boxes(values):
    """Two XYWH rectangles; zero-sized rectangles disable an object."""
    if len(values) != 8:
        raise ValueError('Each camera needs eight box values: cup XYWH, infuser XYWH.')
    boxes = []
    for x, y, w, h in np.asarray(values).reshape(2, 4):
        if min(x, y, w, h) < 0:
            raise ValueError('Box coordinates and dimensions must be nonnegative.')
        boxes.append(np.array([x, y, x+w, y+h], dtype=np.float32)
                     if w > 0 and h > 0 else None)
    return boxes


class Sam2Masks(Node):
    def __init__(self):
        super().__init__('sam2_masks')
        root = Path(os.environ.get('SAM2_ROOT', str(Path.home()/'sam2_home')))
        checkpoint = os.environ.get('SAM2_CHECKPOINT', str(
            root/'checkpoints/sam2.1_hiera_small.pt'))
        defaults = dict(camera_topic='/fr3_camera/color/image_raw',
                        clair_topic='/fr3_clair/camera/color/image_raw',
                        checkpoint=checkpoint, display=True, rate_hz=15.0,
                        compile_model=False, log_performance=False, keep_running_on_close=False,
                        camera_boxes=[0]*8, clair_boxes=[0]*8)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.display = self.get_parameter('display').value
        self.keep_running_on_close = self.get_parameter('keep_running_on_close').value
        self.preview_visible = self.display
        self._preview_windows = set()
        self.log_performance = self.get_parameter('log_performance').value
        rate = float(self.get_parameter('rate_hz').value)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError('rate_hz must be positive.')
        checkpoint = Path(self.get_parameter('checkpoint').value).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f'SAM checkpoint missing: {checkpoint}. Run install_sam2.sh.')
        if not torch.cuda.is_available():
            raise RuntimeError('SAM needs CUDA. Run it through the installed sam2_masks executable.')
        self.bridge = CvBridge()
        self.latest = {}
        self.stamps = {}
        self.boxes, self.shapes, self.mask_publishers = {}, {}, {}
        self.image_subscriptions = []
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for camera in CAMERAS:
            values = self.get_parameter(camera+'_boxes').value
            self.boxes[camera] = None if self.display and not any(values) else roi_boxes(values)
            topic = self.get_parameter(camera+'_topic').value
            self.image_subscriptions.append(self.create_subscription(
                Image, topic, lambda msg, key=camera: self.latest.update({key: msg}), qos))
            self.mask_publishers[camera] = [self.create_publisher(
                Image, f'/sam2/{camera}/{name}/mask', qos) for name in OBJECTS]
        if not self.display and not any(
                box is not None for boxes in self.boxes.values() for box in boxes):
            raise ValueError('Headless mode needs camera_boxes or clair_boxes in the parameter file.')
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.backends.cuda.matmul.allow_tf32 = True
        compile_model = self.get_parameter('compile_model').value
        self.get_logger().info('Loading SAM 2.1 Small video tracker on CUDA...')
        self.predictor = build_sam2_video_predictor(
            'configs/sam2.1/sam2.1_hiera_s.yaml', str(checkpoint), device='cuda',
            vos_optimized=compile_model)
        if compile_model:
            # Torch 2.8 may recycle this CUDA-graph output before the mask decoder
            # reads it. Keep an eager copy, as SAM's VOS class does for other outputs.
            attention = self.predictor.memory_attention.forward
            self.predictor.memory_attention.forward = lambda *a, **kw: attention(*a, **kw).clone()
        self._compile_notice = compile_model
        self.trackers = {camera: Sam2VideoStream(self.predictor) for camera in CAMERAS}
        self.stats = {camera: [0, 0.] for camera in CAMERAS}
        self.stats_since = time.perf_counter()
        self.next_camera = 0
        self.timer = self.create_timer(1/(2*rate), self.process_frame)
        self.get_logger().info('Ready. Draw object boxes; C skips an absent object.'
                               if any(boxes is None for boxes in self.boxes.values())
                               else 'Ready. Using saved object boxes.')

    def select_boxes(self, camera, bgr):
        boxes = []
        for name in OBJECTS:
            prompt = bgr.copy()
            cv2.putText(prompt, f'{name}: draw box, Enter accepts, C skips',
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            self.get_logger().info(f'{camera}: select {name}.')
            x, y, w, h = cv2.selectROI('SAM2 '+camera, prompt, False, False)
            boxes.append(np.array([x, y, x+w, y+h], dtype=np.float32)
                         if w > 0 and h > 0 else None)
        if not self.preview_visible:
            try:
                cv2.destroyWindow('SAM2 '+camera)
            except cv2.error:
                pass
        return boxes

    def _hide_preview(self):
        if not self.preview_visible:
            return
        self.preview_visible = False
        for window in self._preview_windows:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
        self._preview_windows.clear()
        self.get_logger().info('Preview hidden; masks continue. Ctrl+C in launch stops segmentation.')

    def _preview_closed(self):
        for window in self._preview_windows:
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return True
            except cv2.error:
                return True
        return False

    def process_frame(self):
        if self.display:
            key = cv2.waitKey(1) & 255
            if self.keep_running_on_close and self.preview_visible and self._preview_closed():
                self._hide_preview()
            if key in (ord('r'), ord('R')):
                self.boxes = {name: None for name in CAMERAS}
                for tracker in self.trackers.values():
                    tracker.reset()
            elif key in (ord('q'), ord('Q')):
                if self.keep_running_on_close:
                    self._hide_preview()
                else:
                    rclpy.shutdown()
                    return
        message = None
        for _ in CAMERAS:
            camera = CAMERAS[self.next_camera]
            self.next_camera = (self.next_camera+1) % len(CAMERAS)
            message = self.latest.pop(camera, None)
            if message is not None:
                break
        if message is None:
            return
        rgb = self.bridge.imgmsg_to_cv2(message, desired_encoding='rgb8')
        h, w = rgb.shape[:2]
        stamp = (message.header.stamp.sec, message.header.stamp.nanosec)
        if camera in self.stamps and stamp < self.stamps[camera]:
            self.trackers[camera].reset()
            if self.display:
                self.boxes[camera] = None
            else:
                raise RuntimeError(f'{camera}: simulation restarted; restart SAM with fresh saved boxes.')
        self.stamps[camera] = stamp
        previous = self.shapes.get(camera)
        if previous is not None and previous != (h, w):
            self.trackers[camera].reset()
            if self.display:
                self.boxes[camera] = None
            else:
                raise RuntimeError(f'{camera}: image size changed; restart SAM with fresh saved boxes.')
        self.shapes[camera] = (h, w)
        if self.boxes[camera] is None:
            self.boxes[camera] = self.select_boxes(camera, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if self._compile_notice:
            self.get_logger().info('Compiling SAM on real frames; initial masks can take several minutes...')
            if self.preview_visible:
                preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(preview, 'Compiling SAM; first masks may take a few minutes',
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                cv2.imshow('SAM2 '+camera, preview)
                self._preview_windows.add('SAM2 '+camera)
                cv2.waitKey(1)
            self._compile_notice = False
        started = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            masks = self.trackers[camera].process(rgb, self.boxes[camera])
        self.stats[camera][0] += 1
        self.stats[camera][1] += 1000*(time.perf_counter()-started)
        for publisher, mask in zip(self.mask_publishers[camera], masks):
            output = self.bridge.cv2_to_imgmsg(mask.astype(np.uint8)*255, encoding='mono8')
            output.header = message.header
            publisher.publish(output)
        if self.preview_visible:
            preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            overlay = preview.copy()
            for mask, color in zip(masks, COLORS):
                overlay[mask] = color
            preview = cv2.addWeighted(preview, .6, overlay, .4, 0)
            hint = 'R: reselect boxes   Q: ' + ('hide preview' if self.keep_running_on_close else 'quit')
            cv2.putText(preview, hint, (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            cv2.imshow('SAM2 '+camera, preview)
            self._preview_windows.add('SAM2 '+camera)
        now = time.perf_counter()
        if self.log_performance and now-self.stats_since >= 5:
            for name, (count, milliseconds) in self.stats.items():
                if count:
                    self.get_logger().info(f'{name}: {count/(now-self.stats_since):.1f} FPS, '
                                           f'tracker {milliseconds/count:.1f} ms/frame')
                self.stats[name] = [0, 0.]
            self.stats_since = now


def main():
    rclpy.init()
    node = None
    try:
        node = Sam2Masks()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
