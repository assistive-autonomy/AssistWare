"""Register a fixed marker board once; recover the camera pose after remounting."""
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from sensor_msgs.msg import Image, CameraInfo
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from .charuco_geometry import (
    MarkerGridGeometry, camera_from_board, mean_transform, register_board, rigid_transform,
)
from .plane import matrix_to_quaternion, quaternion_to_matrix


def transform_matrix(transform):
    t, q = transform.translation, transform.rotation
    result = np.eye(4)
    result[:3, :3] = quaternion_to_matrix(q.x, q.y, q.z, q.w)
    result[:3, 3] = [t.x, t.y, t.z]
    return result


def pose_difference(first, second):
    distance = float(np.linalg.norm(first[:3, 3]-second[:3, 3]))
    angle = float(np.degrees(np.arccos(np.clip(
        (np.trace(first[:3, :3].T @ second[:3, :3])-1)/2, -1., 1.))))
    return distance, angle


class BoardTF(Node):
    def __init__(self, **kwargs):
        super().__init__('board_camera_calibration', **kwargs)
        for name, value in [('reference_file', ''), ('enroll', False), ('recalibrate', False),
                            ('image_topic', '/camera/camera/color/image_raw'),
                            ('info_topic', '/camera/camera/color/camera_info'),
                            ('sample_count', 30)]:
            self.declare_parameter(name, value)
        self.path = Path(self.get_parameter('reference_file').value).expanduser().resolve()
        self.reference = json.loads(self.path.read_text())
        self.enroll = bool(self.get_parameter('enroll').value)
        self.world_frame = self.reference.get('world_frame', 'world')
        self.camera_frame = self.reference.get('camera_frame', 'camera_link')
        self.sample_count = int(self.get_parameter('sample_count').value)
        if self.sample_count < 15:
            raise ValueError('Use at least 15 stationary board samples')
        self.world_board = None if self.enroll else rigid_transform(self.reference['world_board'])
        self.baseline = rigid_transform(self.reference['baseline_world_link'])
        self.broadcaster = TransformBroadcaster(self)
        self.status = self.create_publisher(String, '/hardware_bringup/calibration_status', 1)
        self.image = self.info = self.accepted = self.last_stamp = None
        self.samples, self.errors = [], []
        self.capturing = False
        self.capture_subscriptions = []
        self.observation_timer = None
        self.geometry = self.buffer = self.listener = self.bridge = None
        self.state = 'ready'
        self.last_warning = 0.
        self.create_timer(1/30, self.publish_transform)
        self.create_service(Trigger, '~/recalibrate', self.recalibrate)
        if self.enroll or self.get_parameter('recalibrate').value:
            self._begin_capture()
        else:
            if 'saved_world_link' not in self.reference:
                raise ValueError('No saved camera pose. Place the board and launch with recalibrate:=true.')
            self.accepted = rigid_transform(self.reference['saved_world_link'])
            self.get_logger().info('Using saved camera calibration; no board required.')

    def _begin_capture(self):
        if not self.capturing:
            self.geometry = MarkerGridGeometry.grid(**self.reference['board'])
            self.buffer = Buffer(node=self)
            self.listener = TransformListener(self.buffer, self)
            self.bridge = CvBridge()
            self.capture_subscriptions = [
                self.create_subscription(Image, self.get_parameter('image_topic').value,
                    lambda msg: setattr(self, 'image', msg), qos_profile_sensor_data),
                self.create_subscription(CameraInfo, self.get_parameter('info_topic').value,
                    lambda msg: setattr(self, 'info', msg), qos_profile_sensor_data)]
            self.observation_timer = self.create_timer(.2, self.observe)
        self.capturing = True
        self.accepted = None
        self.image = self.info = self.last_stamp = None
        self.samples.clear()
        self.errors.clear()
        self.announce('calibrating')
        self.get_logger().info('Waiting for the fixed board; keep camera and board stationary.')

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

    def _save_reference(self):
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.reference, indent=2)+'\n')
        os.replace(temporary, self.path)

    def recalibrate(self, _request, response):
        self._begin_capture()
        response.success, response.message = True, 'Collecting a fresh stationary camera pose.'
        return response

    def announce(self, state):
        self.state = state
        self.status.publish(String(data=state))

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
                self.announce('waiting_for_board')
                return
            link_optical = transform_matrix(self.buffer.lookup_transform(
                self.camera_frame, info.header.frame_id, Time()).transform)
            observation = result['transform']
            self.samples.append(observation)
            self.errors.append(float(result['rms_px']))
            self.announce('calibrating')
            if len(self.samples) < self.sample_count:
                return
            summary = mean_transform(self.samples[-self.sample_count:], translation_tolerance=.004,
                                     rotation_tolerance_deg=.3, min_samples=self.sample_count-3)
            average = summary['transform']
            if self.enroll:
                # Preserve the approved world frame, including any board/backing thickness.
                self.world_board = register_board(self.baseline @ link_optical, average)
                self.reference.update(world_board=self.world_board.tolist(),
                    enrollment=dict(samples=summary['inlier_count'],
                                    rms_px=float(np.mean(self.errors[-self.sample_count:])),
                                    translation_spread_m=summary['translation_spread'],
                                    rotation_spread_deg=summary['rotation_spread_deg']),
                    reference_image=dict(width=info.width, height=info.height,
                                         camera_matrix=list(info.k), distortion=list(info.d),
                                         optical_frame=info.header.frame_id))
                backup = self.path.with_suffix('.before-enrollment.json')
                if not backup.exists():
                    backup.write_bytes(self.path.read_bytes())
                self.enroll = False
            self.accepted = camera_from_board(self.world_board, average, link_optical)
            self.reference['saved_world_link'] = self.accepted.tolist()
            self._save_reference()
            self._finish_capture()
            self.samples.clear()
            self.errors.clear()
            self.announce('ready')
            self.get_logger().info(
                f'BOARD CALIBRATED: {summary["inlier_count"]} stationary samples; '
                f'pose spread {1000*summary["translation_spread"]:.2f} mm, '
                f'{summary["rotation_spread_deg"]:.3f} deg. Reference: {self.path}')
        except (TransformException, ValueError, cv2.error) as exc:
            self.samples = self.samples[-self.sample_count+1:]
            self.errors = self.errors[-self.sample_count+1:]
            if time.monotonic()-self.last_warning > 5:
                self.get_logger().warning(f'Board calibration not accepted: {exc}')
                self.last_warning = time.monotonic()

    def publish_transform(self):
        self.status.publish(String(data=self.state))
        if self.accepted is None:
            return
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id, transform.child_frame_id = self.world_frame, self.camera_frame
        t, q = self.accepted[:3, 3], matrix_to_quaternion(self.accepted[:3, :3])
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = map(float, t)
        transform.transform.rotation.x, transform.transform.rotation.y, transform.transform.rotation.z, transform.transform.rotation.w = map(float, q)
        self.broadcaster.sendTransform(transform)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = BoardTF()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
