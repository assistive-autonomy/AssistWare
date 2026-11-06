#!/usr/bin/env python3
"""Cup and infuser masks from the two Isaac RGB camera topics."""
import os
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from yolo_model import OBJECTS, YoloMasks

CAMERAS = ('camera', 'clair')
COLORS = ((40, 220, 255), (255, 100, 220))


def roi_boxes(values):
    if len(values) != 8 or min(values) < 0:
        raise ValueError('Each camera needs eight nonnegative values: cup XYWH, infuser XYWH.')
    return [np.array([x, y, x+w, y+h], dtype=np.float32) if w > 0 and h > 0 else None
            for x, y, w, h in np.asarray(values).reshape(2, 4)]


class YoloNode(Node):
    def __init__(self):
        super().__init__('yolo_masks')
        root = Path(os.environ.get('YOLO_ROOT', str(Path.home()/'yolo_home')))
        model = os.environ.get('YOLO_CHECKPOINT', str(root/'checkpoints/yoloe-26m-seg.pt'))
        defaults = dict(model=model, image_size=640, confidence=.20, rate_hz=15.0,
                        display=True, log_performance=False, keep_running_on_close=False,
                        camera_topic='/fr3_camera/color/image_raw',
                        clair_topic='/fr3_clair/camera/color/image_raw',
                        camera_boxes=[0]*8, clair_boxes=[0]*8,
                        camera_reference='', clair_reference='')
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
        model = Path(self.get_parameter('model').value).expanduser()
        if not model.is_file():
            raise FileNotFoundError(f'YOLO weights missing: {model}. Run install_yolo.sh.')
        self.bridge = CvBridge()
        self.latest, self.boxes, self.references, self.mask_publishers = {}, {}, {}, {}
        self.image_subscriptions = []
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for camera in CAMERAS:
            values = self.get_parameter(camera+'_boxes').value
            self.boxes[camera] = None if self.display and not any(values) else roi_boxes(values)
            reference = self.get_parameter(camera+'_reference').value
            self.references[camera] = cv2.imread(str(Path(reference).expanduser())) if reference else None
            if reference and self.references[camera] is None:
                raise FileNotFoundError(f'Cannot read {camera} reference image: {reference}')
            self.image_subscriptions.append(self.create_subscription(
                Image, self.get_parameter(camera+'_topic').value,
                lambda msg, key=camera: self.latest.update({key: msg}), qos))
            self.mask_publishers[camera] = [self.create_publisher(
                Image, f'/yolo/{camera}/{name}/mask', qos) for name in OBJECTS]
        if not self.display and not any(
                box is not None for boxes in self.boxes.values() for box in boxes):
            raise ValueError('Headless mode needs camera_boxes or clair_boxes in the parameter file.')
        self.get_logger().info(f'Loading {model.name} on CUDA...')
        self.segmenter = YoloMasks(model, self.get_parameter('image_size').value,
                                   self.get_parameter('confidence').value)
        self.next_camera = 0
        self.stats = {camera: [0, 0.] for camera in CAMERAS}
        self.stats_since = time.perf_counter()
        self.timer = self.create_timer(1/(2*rate), self.process_frame)
        self.get_logger().info(('Ready. Draw cup, then infuser, in each view. R redraws; Q '
                               + ('hides preview.' if self.keep_running_on_close else 'quits.'))
                               if any(boxes is None for boxes in self.boxes.values())
                               else 'Ready. Using saved reference boxes.')

    def select_boxes(self, camera, bgr):
        boxes = []
        for name in OBJECTS:
            prompt = bgr.copy()
            cv2.putText(prompt, f'{name}: draw box, Enter accepts, C skips',
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            self.get_logger().info(f'{camera}: select {name}.')
            x, y, w, h = cv2.selectROI('YOLO '+camera, prompt, False, False)
            boxes.append(np.array([x, y, x+w, y+h], dtype=np.float32)
                         if w > 0 and h > 0 else None)
        if not self.preview_visible:
            try:
                cv2.destroyWindow('YOLO '+camera)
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
                self.boxes = {camera: None for camera in CAMERAS}
                self.references = {camera: None for camera in CAMERAS}
                self.segmenter.reset()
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
        bgr = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        if camera not in self.segmenter.profiles:
            reference = self.references[camera]
            if reference is None:
                reference = bgr
            if self.boxes[camera] is None:
                self.boxes[camera] = self.select_boxes(camera, reference)
            self.segmenter.initialize(camera, reference, self.boxes[camera])
        started = time.perf_counter()
        masks = self.segmenter.predict(camera, bgr)
        self.stats[camera][0] += 1
        self.stats[camera][1] += 1000*(time.perf_counter()-started)
        for publisher, mask in zip(self.mask_publishers[camera], masks):
            output = self.bridge.cv2_to_imgmsg(mask.astype(np.uint8)*255, encoding='mono8')
            output.header = message.header
            publisher.publish(output)
        if self.preview_visible:
            overlay = bgr.copy()
            for mask, color in zip(masks, COLORS):
                overlay[mask] = color
            preview = cv2.addWeighted(bgr, .6, overlay, .4, 0)
            hint = 'R: new reference boxes   Q: ' + ('hide preview' if self.keep_running_on_close else 'quit')
            cv2.putText(preview, hint, (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            cv2.imshow('YOLO '+camera, preview)
            self._preview_windows.add('YOLO '+camera)
        now = time.perf_counter()
        if self.log_performance and now-self.stats_since >= 5:
            for name, (count, milliseconds) in self.stats.items():
                if count:
                    self.get_logger().info(f'{name}: {count/(now-self.stats_since):.1f} FPS, '
                                           f'YOLO {milliseconds/count:.1f} ms/frame')
                self.stats[name] = [0, 0.]
            self.stats_since = now


def main():
    rclpy.init()
    node = None
    try:
        node = YoloNode()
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
