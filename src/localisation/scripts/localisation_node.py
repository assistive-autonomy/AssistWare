#!/usr/bin/env python3
"""World poses and masked RGB-D centroids in the scene's object order."""
import json
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from std_msgs.msg import String

CAMERAS = ('camera', 'clair')
OUTPUT_TOPICS = {'camera': '/f2g_camera/object_poses', 'clair': '/f2g_clair/object_poses',
                 'rgbd_camera': '/rgbd_ptc_camera/object_poses', 'rgbd_clair': '/rgbd_ptc_calir/object_poses'}
SOURCES = tuple(OUTPUT_TOPICS)
OBJECTS = ('tea_cup', 'tea_infuser')
MAX_AGE = 2.0


def rigid_transform(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4, rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-4, rtol=0)):
        raise ValueError('Expected a finite rigid 4x4 transform.')
    return matrix


def capture_metadata(data):
    camera, stamp = data['camera'], data['stamp']
    if camera not in CAMERAS or not isinstance(data['objects'], dict):
        raise ValueError('Unknown camera or invalid object map.')
    sec, nanosec = stamp['sec'], stamp['nanosec']
    if type(sec) is not int or type(nanosec) is not int or not 0 <= sec < 2**31 or not 0 <= nanosec < 10**9:
        raise ValueError('Invalid capture timestamp.')
    return camera, Time(sec=sec, nanosec=nanosec), rigid_transform(data['T_world_optical'])


def pose_array(names, estimates, stamp):
    message = PoseArray()
    message.header.frame_id, message.header.stamp = 'world', stamp
    for name in names:
        values = estimates.get(name, [float('nan')]*7) if name in OBJECTS else [float('nan')]*7
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, values[:3])
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, values[3:])
        message.poses.append(pose)
    return message


class Localisation(Node):
    def __init__(self):
        super().__init__('localisation')
        self.echo = self.declare_parameter('echo', False).value
        self.names, self.estimates = [], {}
        self.truth, self.truth_received = None, None
        self._last_echo = 0.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pose_publishers = {source: self.create_publisher(PoseArray, topic, 1)
                                for source, topic in OUTPUT_TOPICS.items()}
        self.create_subscription(String, '/fr3/object_names', self._names, qos)
        self.create_subscription(String, '/f2g/predictions', self._predictions, qos)
        self.create_subscription(String, '/rgbd_ptc/observations', self._rgbd_observations, qos)
        if self.echo:
            self.create_subscription(PoseArray, '/fr3/object_poses', self._truth, qos)
            self.get_logger().warning('F2G canonical frames and Isaac USD pivots can differ; '
                                      'position differences are diagnostic and orientations may not match.')
        self.create_timer(.1, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _names(self, message):
        try:
            names = json.loads(message.data)
            if not isinstance(names, list) or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names):
                raise ValueError('Object names must be a JSON list of unique strings.')
            if names != self.names:
                self.names, self.truth, self.truth_received = names, None, None
                for source in SOURCES:
                    self._publish(source)
        except (ValueError, TypeError) as error:
            self.get_logger().warning(f'Rejected object names: {error}')

    def _predictions(self, message):
        try:
            data = json.loads(message.data)
            camera, stamp, world = capture_metadata(data)
            estimates = {}
            for name in OBJECTS:
                if name in data['objects']:
                    matrix = world @ rigid_transform(data['objects'][name]['T_cam_obj'])
                    estimates[name] = np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]
            self._store(camera, estimates, stamp)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.get_logger().warning(f'Rejected F2G prediction: {error}')

    def _rgbd_observations(self, message):
        try:
            data = json.loads(message.data)
            camera, stamp, world = capture_metadata(data)
            estimates = {}
            for name in OBJECTS:
                if name in data['objects']:
                    observation = data['objects'][name]
                    total = np.asarray(observation['sum_xyz_cam'], dtype=float)
                    count = observation['point_count']
                    if total.shape != (3,) or not np.isfinite(total).all() or type(count) is not int or count < 50:
                        raise ValueError('Centroids require a finite XYZ sum and at least 50 points.')
                    estimates[name] = np.r_[world[:3, :3] @ (total/count) + world[:3, 3], [np.nan]*4]
            self._store('rgbd_'+camera, estimates, stamp)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.get_logger().warning(f'Rejected RGB-D observation: {error}')

    def _store(self, source, estimates, stamp):
        self.estimates[source] = dict(poses=estimates, stamp=stamp, received=time.monotonic(), expired=False)
        self._publish(source)

    def _publish(self, camera):
        entry = self.estimates.get(camera)
        fresh = entry is not None and time.monotonic()-entry['received'] <= MAX_AGE
        self.pose_publishers[camera].publish(pose_array(
            self.names, entry['poses'] if fresh else {}, entry['stamp'] if entry else Time()))

    def _truth(self, message):
        if message.header.frame_id == 'world' and len(message.poses) == len(self.names):
            self.truth = dict(zip(self.names, message.poses))
            self.truth_received = time.monotonic()

    def _tick(self):
        now = time.monotonic()
        for camera, entry in self.estimates.items():
            if not entry['expired'] and now-entry['received'] > MAX_AGE:
                entry['expired'] = True
                self._publish(camera)
        if self.echo and now-self._last_echo >= 1.:
            self._last_echo = now
            self._echo(now)

    def _echo(self, now):
        for name in OBJECTS:
            truth = self.truth.get(name) if self.truth and now-self.truth_received <= MAX_AGE else None
            values = (np.array([truth.position.x, truth.position.y, truth.position.z,
                                truth.orientation.x, truth.orientation.y, truth.orientation.z, truth.orientation.w])
                      if truth else np.full(7, np.nan))
            rows = [('Isaac', values, self.truth_received)]
            for source in SOURCES:
                entry = self.estimates.get(source)
                fresh = entry and now-entry['received'] <= MAX_AGE
                label = f'RGBD({source[5:]})' if source.startswith('rgbd_') else source.title()
                rows.append((label, entry['poses'].get(name, np.full(7, np.nan)) if fresh
                             else np.full(7, np.nan), entry['received'] if entry else None))
            lines = []
            for source, pose, received in rows:
                age = f'{now-received:.1f}s' if received is not None else 'missing'
                delta = np.linalg.norm(pose[:3]-values[:3])
                xyz, quat = (' '.join(f'{v:+.3f}' for v in part) for part in (pose[:3], pose[3:]))
                lines.append(f'{name} {source}: xyz [{xyz}] xyzw [{quat}] age={age}'
                             + (f' dIsaac={delta:.3f}m' if source != 'Isaac' else ''))
            self.get_logger().info('\n'.join(lines))


def main():
    rclpy.init()
    node = Localisation()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
