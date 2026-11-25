"""Measure camera extrinsics against the registered board and save them once."""
import time

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo
from tf2_ros import Buffer, TransformException, TransformListener

from .calibration_store import save_reference
from .charuco_geometry import MarkerGridGeometry, camera_from_board, mean_transform, rigid_transform
from .plane import quaternion_to_matrix
from .saved_extrinsics import SavedExtrinsics, run


def transform_matrix(transform):
    t, q = transform.translation, transform.rotation
    result = np.eye(4)
    result[:3, :3] = quaternion_to_matrix(q.x, q.y, q.z, q.w)
    result[:3, 3] = [t.x, t.y, t.z]
    return result


class BoardTF(SavedExtrinsics):
    def __init__(self, **kwargs):
        super().__init__(load_saved=False, **kwargs)
        self.world_board = rigid_transform(self.reference['world_board'])
        self.geometry = MarkerGridGeometry.grid(**self.reference['board'])
        self.sample_count = 30
        self.image = self.info = self.last_stamp = None
        self.samples, self.errors = [], []
        self.last_warning = 0.
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.bridge = CvBridge()
        self.capture_subscriptions = [
            self.create_subscription(Image, '/camera/camera/color/image_raw',
                lambda msg: setattr(self, 'image', msg), qos_profile_sensor_data),
            self.create_subscription(CameraInfo, '/camera/camera/color/camera_info',
                lambda msg: setattr(self, 'info', msg), qos_profile_sensor_data)]
        self.capturing = True
        self.observation_timer = self.create_timer(.2, self.observe)
        self.get_logger().info(f'Calibrating camera extrinsics; saved file: {self.path}')
        self.get_logger().info('Keep the camera still and the board at its registered island position.')

    def observe(self):
        if not self.capturing:
            return
        image, info = self.image, self.info
        if image is None or info is None:
            return
        stamp = (image.header.stamp.sec, image.header.stamp.nanosec)
        if stamp == self.last_stamp:
            return
        self.last_stamp = stamp
        age = (self.get_clock().now()-Time.from_msg(image.header.stamp)).nanoseconds/1e9
        if (not -.05 <= age <= .5 or image.header.frame_id != info.header.frame_id
                or image.width != info.width or image.height != info.height
                or info.distortion_model not in ('plumb_bob', 'rational_polynomial')):
            return
        try:
            image_bgr = self.bridge.imgmsg_to_cv2(image, 'bgr8')
            result = self.geometry.detect(image_bgr, np.array(info.k).reshape(3, 3), np.array(info.d))
            if result is None:
                self.samples.clear()
                self.errors.clear()
                self.announce('waiting_for_board')
                return
            link_optical = transform_matrix(self.buffer.lookup_transform(
                self.camera_frame, info.header.frame_id, Time()).transform)
            self.samples.append(result['transform'])
            self.errors.append(float(result['rms_px']))
            self.announce('calibrating')
            if len(self.samples) < self.sample_count:
                return
            summary = mean_transform(self.samples[-self.sample_count:], translation_tolerance=.004,
                                     rotation_tolerance_deg=.3, min_samples=self.sample_count-3)
            accepted = camera_from_board(self.world_board, summary['transform'], link_optical)
            reference = dict(self.reference, saved_world_link=accepted.tolist(),
                calibration=dict(samples=summary['inlier_count'],
                                 rms_px=float(np.mean(self.errors[-self.sample_count:])),
                                 translation_spread_m=summary['translation_spread'],
                                 rotation_spread_deg=summary['rotation_spread_deg']))
            save_reference(self.path, reference)
            self.reference, self.accepted = reference, accepted
            self._finish_capture()
            self.announce('ready')
            self.get_logger().info(
                f'BOARD CALIBRATED: {summary["inlier_count"]} stationary samples; '
                f'pose spread {1000*summary["translation_spread"]:.2f} mm, '
                f'{summary["rotation_spread_deg"]:.3f} deg. Saved: {self.path}')
        except (OSError, TransformException, ValueError, cv2.error) as exc:
            self.samples = self.samples[-self.sample_count+1:]
            self.errors = self.errors[-self.sample_count+1:]
            if time.monotonic()-self.last_warning > 5:
                self.get_logger().warning(f'Board calibration not accepted: {exc}')
                self.last_warning = time.monotonic()

    def _finish_capture(self):
        self.capturing = False
        self.destroy_timer(self.observation_timer)
        self.observation_timer = None
        for subscription in self.capture_subscriptions:
            self.destroy_subscription(subscription)
        self.capture_subscriptions.clear()
        self.listener.unregister()
        self.geometry = self.buffer = self.listener = self.bridge = None
        self.image = self.info = None
        self.samples.clear()
        self.errors.clear()


def main(args=None):
    run(BoardTF, args)
