#!/usr/bin/env python3
"""World poses and masked RGB-D centroids in the scene's object order."""
import json
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from scipy.spatial.transform import Rotation
from std_msgs.msg import String

from pose_stabiliser import PoseStabiliser

CAMERAS = ('camera', 'clair')
OUTPUT_TOPICS = {'camera': '/f2g_camera/object_poses', 'clair': '/f2g_clair/object_poses',
                 'rgbd_camera': '/rgbd_ptc_camera/object_poses', 'rgbd_clair': '/rgbd_ptc_calir/object_poses'}
TRUTH_TOPICS = {'isaac_camera': '/isaac_camera/object_poses', 'isaac_clair': '/isaac_clair/object_poses'}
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


def capture_stamp(stamp):
    sec, nanosec = stamp['sec'], stamp['nanosec']
    if type(sec) is not int or type(nanosec) is not int or not 0 <= sec < 2**31 or not 0 <= nanosec < 10**9:
        raise ValueError('Invalid capture timestamp.')
    return Time(sec=sec, nanosec=nanosec)


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec/1e9


def capture_metadata(data):
    camera = data['camera']
    if camera not in CAMERAS or not isinstance(data['objects'], dict):
        raise ValueError('Unknown camera or invalid object map.')
    return camera, capture_stamp(data['stamp']), rigid_transform(data['T_world_optical'])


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
        self.mode = self.declare_parameter('type', 'sim').value
        if self.mode not in ('sim', 'real'):
            raise ValueError('type must be sim or real')
        self.echo = self.declare_parameter('echo', False).value
        names = self.declare_parameter('object_names', list(OBJECTS)).value
        self.names, self.estimates = [], {}
        self.real_points = {}
        self.truth, self.truth_received = None, None
        self.truth_message = None
        self._last_echo = 0.
        window = self.declare_parameter('stability_window', 8).value
        table_z = self.declare_parameter('table_z', -.00177284545304).value
        self.stabilisers = {name: PoseStabiliser(name, window=window, table_z=table_z, max_age=MAX_AGE)
                            for name in OBJECTS}
        self.fusion_inputs = {}
        self.fusion_received = {}
        self.fusion_ready, self.fusion_reset_time = True, 0.
        self.stable_publishers = {name: self.create_publisher(PoseStamped, f'/{name}_pose', 1)
                                  for name in OBJECTS}
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pose_publishers = {source: self.create_publisher(PoseArray, topic, 1)
                                for source, topic in (OUTPUT_TOPICS | TRUTH_TOPICS).items()}
        for source, topic in (OUTPUT_TOPICS | TRUTH_TOPICS).items():
            self.create_subscription(PoseArray, topic,
                                     lambda message, key=source: self._fusion_input(message, key), qos)
        if self.mode == 'sim':
            self.create_subscription(String, '/fr3/object_names', self._names, qos)
            self.create_subscription(String, '/f2g/predictions', self._predictions, qos)
            self.create_subscription(String, '/rgbd_ptc/observations', self._rgbd_observations, qos)
            self.create_subscription(PoseArray, '/fr3/object_poses', self._truth, qos)
            if self.echo:
                self.get_logger().warning('F2G canonical frames and Isaac USD pivots can differ; '
                                          'position differences are diagnostic and orientations may not match.')
        else:
            self.names = list(names)
            if not self.names or len(set(self.names)) != len(self.names):
                raise ValueError('object_names must be a nonempty list of unique names')
            self.name_publisher = self.create_publisher(String, '/fr3/object_names', 1)
            self.create_subscription(String, '/hardware_bringup/f2g/predictions', self._real_predictions, qos)
            self.create_subscription(String, '/hardware_bringup/calibration_status', self._fusion_calibration, qos)
            for name in OBJECTS:
                self.create_subscription(PointCloud2, f'/object_tracker/{name}/points',
                                         lambda message, key=name: self._real_cloud(message, key), qos)
        self.create_timer(.1, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _names(self, message):
        try:
            names = json.loads(message.data)
            if not isinstance(names, list) or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names):
                raise ValueError('Object names must be a JSON list of unique strings.')
            if names != self.names:
                self.names, self.truth, self.truth_received = names, None, None
                self.truth_message = None
                self.fusion_inputs.clear()
                self.fusion_received.clear()
                for stabiliser in self.stabilisers.values():
                    stabiliser.reset()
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

    def _real_fresh(self, stamp):
        return -.05 <= self.get_clock().now().nanoseconds/1e9-stamp_seconds(stamp) <= MAX_AGE

    def _real_predictions(self, message):
        try:
            data = json.loads(message.data)
            stamp = capture_stamp(data['stamp'])
            if data['frame_id'] != 'world' or not isinstance(data['objects'], dict):
                raise ValueError('Real F2G predictions must use the world frame and an object map')
            previous = self.estimates.get('camera')
            if not self._real_fresh(stamp) or (previous and stamp_seconds(stamp) < stamp_seconds(previous['stamp'])):
                return
            estimates = {}
            for name in OBJECTS:
                if name in data['objects']:
                    matrix = rigid_transform(data['objects'][name]['T_world_obj'])
                    estimates[name] = np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]
            self._store('camera', estimates, stamp)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.get_logger().warning(f'Rejected real F2G prediction: {error}')

    def _real_cloud(self, message, name):
        try:
            stamp = capture_stamp(dict(sec=message.header.stamp.sec, nanosec=message.header.stamp.nanosec))
            if message.header.frame_id != 'world' or name not in OBJECTS:
                raise ValueError('Real object clouds must use the world frame and a known object')
            previous = self.real_points.get(name)
            if not self._real_fresh(stamp) or (previous and stamp_seconds(stamp) < stamp_seconds(previous['stamp'])):
                return
            points = point_cloud2.read_points_numpy(message, field_names=('x', 'y', 'z'), skip_nans=True)
            points = points.reshape(-1, 3)
            points = points[np.isfinite(points).all(axis=1)]
            pose = np.r_[points.mean(axis=0, dtype=np.float64), [np.nan]*4] if len(points) >= 50 else None
            self.real_points[name] = dict(pose=pose, stamp=stamp, received=time.monotonic())
            self._real_rgbd()
            self._publish('rgbd_camera')
        except (ValueError, TypeError, KeyError, OverflowError, AssertionError) as error:
            self.get_logger().warning(f'Rejected real RGB-D cloud: {error}')

    def _real_rgbd(self):
        if not self.real_points:
            return
        now = time.monotonic()
        poses = {name: entry['pose'] for name, entry in self.real_points.items()
                 if entry['pose'] is not None and now-entry['received'] <= MAX_AGE
                 and self._real_fresh(entry['stamp'])}
        latest = max(self.real_points.values(), key=lambda entry: stamp_seconds(entry['stamp']))
        self.estimates['rgbd_camera'] = dict(poses=poses, stamp=latest['stamp'], expired=False,
                                           received=max(entry['received'] for entry in self.real_points.values()))

    def _store(self, source, estimates, stamp):
        self.estimates[source] = dict(poses=estimates, stamp=stamp, received=time.monotonic(), expired=False)
        self._publish(source)

    def _publish(self, camera):
        entry = self.estimates.get(camera)
        fresh = entry is not None and time.monotonic()-entry['received'] <= MAX_AGE
        if self.mode == 'real':
            fresh = fresh and camera in ('camera', 'rgbd_camera') and self._real_fresh(entry['stamp'])
        self.pose_publishers[camera].publish(pose_array(
            self.names, entry['poses'] if fresh else {}, entry['stamp'] if entry else Time()))

    def _truth(self, message):
        if self.mode == 'sim' and message.header.frame_id == 'world' and len(message.poses) == len(self.names):
            self.truth = dict(zip(self.names, message.poses))
            self.truth_received = time.monotonic()
            self.truth_message = message

    def _publish_truth(self):
        message = self.truth_message
        if self.mode == 'real' or message is None or time.monotonic()-self.truth_received > MAX_AGE:
            message = pose_array(self.names, {}, message.header.stamp if message else Time())
        for source in TRUTH_TOPICS:
            self.pose_publishers[source].publish(message)

    def _fusion_input(self, message, source):
        if (message.header.frame_id != 'world' or len(message.poses) != len(self.names)
                or stamp_seconds(message.header.stamp) < self.fusion_reset_time
                or self.mode == 'real' and source not in ('camera', 'rgbd_camera')):
            return
        previous = self.fusion_inputs.get(source)
        if previous and stamp_seconds(message.header.stamp) < stamp_seconds(previous.header.stamp):
            if self.mode == 'real':
                return
            self.fusion_inputs.clear()
            self.fusion_received.clear()
            for stabiliser in self.stabilisers.values():
                stabiliser.reset()
            previous = None
        if previous is None or message.header.stamp != previous.header.stamp:
            self.fusion_received[source] = time.monotonic()
        self.fusion_inputs[source] = message

    def _fusion_calibration(self, message):
        self.fusion_ready = message.data == 'ready'
        if not self.fusion_ready:
            self.fusion_reset_time = self.get_clock().now().nanoseconds/1e9
            self.fusion_inputs.clear()
            self.fusion_received.clear()
            for stabiliser in self.stabilisers.values():
                stabiliser.reset()

    def _stabilise(self):
        if not self.stabilisers:
            return
        received_now = time.monotonic()
        inputs = {source: message for source, message in self.fusion_inputs.items()
                  if received_now-self.fusion_received[source] <= MAX_AGE}
        now = self.get_clock().now().nanoseconds/1e9
        if self.mode == 'sim' and inputs:
            source = max(inputs, key=lambda key: stamp_seconds(inputs[key].header.stamp))
            now = stamp_seconds(inputs[source].header.stamp)+received_now-self.fusion_received[source]
        for name, stabiliser in self.stabilisers.items():
            observations = {}
            if self.fusion_ready and name in self.names:
                index = self.names.index(name)
                for source, message in inputs.items():
                    pose = message.poses[index]
                    p, q = pose.position, pose.orientation
                    observations[source] = (stamp_seconds(message.header.stamp),
                                            np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w]))
            values = stabiliser.update(observations, now)
            message = PoseStamped()
            message.header.frame_id = 'world'
            nanoseconds = round(max(0., stabiliser.stamp)*1e9)
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(nanoseconds, 10**9)
            values = np.full(7, np.nan) if values is None else values
            p, q = message.pose.position, message.pose.orientation
            p.x, p.y, p.z = map(float, values[:3])
            q.x, q.y, q.z, q.w = map(float, values[3:])
            self.stable_publishers[name].publish(message)

    def _tick(self):
        now = time.monotonic()
        if self.mode == 'real':
            self.name_publisher.publish(String(data=json.dumps(self.names)))
            self._real_rgbd()
            for source in SOURCES:
                self._publish(source)
        else:
            for camera, entry in self.estimates.items():
                if not entry['expired'] and now-entry['received'] > MAX_AGE:
                    entry['expired'] = True
                    self._publish(camera)
        self._publish_truth()
        self._stabilise()
        if self.echo and now-self._last_echo >= 1.:
            self._last_echo = now
            self._echo(now)

    def _echo(self, now):
        for name in OBJECTS:
            truth = self.truth.get(name) if self.truth and now-self.truth_received <= MAX_AGE else None
            values = (np.array([truth.position.x, truth.position.y, truth.position.z,
                                truth.orientation.x, truth.orientation.y, truth.orientation.z, truth.orientation.w])
                      if truth else np.full(7, np.nan))
            rows = ([('Isaac(camera)', values, None), ('Isaac(clair)', values, None)]
                    if self.mode == 'real' else [('Isaac', values, self.truth_received)])
            for source in SOURCES:
                entry = self.estimates.get(source)
                fresh = entry and now-entry['received'] <= MAX_AGE
                if self.mode == 'real':
                    fresh = fresh and source in ('camera', 'rgbd_camera') and self._real_fresh(entry['stamp'])
                label = f'RGBD({source[5:]})' if source.startswith('rgbd_') else f'F2G({source})'
                rows.append((label, entry['poses'].get(name, np.full(7, np.nan)) if fresh
                             else np.full(7, np.nan), entry['received'] if entry else None))
            lines = []
            for source, pose, received in rows:
                age = f'{now-received:.1f}s' if received is not None else 'missing'
                delta = np.linalg.norm(pose[:3]-values[:3])
                xyz, quat = (' '.join(f'{v:+.3f}' for v in part) for part in (pose[:3], pose[3:]))
                lines.append(f'{name} {source}: xyz [{xyz}] xyzw [{quat}] age={age}'
                             + (f' dIsaac={delta:.3f}m' if self.mode == 'sim' and source != 'Isaac' else ''))
            self.get_logger().info('\n'.join(lines))
            if self.stabilisers and self.stabilisers[name].pose is not None:
                stabiliser = self.stabilisers[name]
                values = stabiliser.pose
                state = 'stationary' if stabiliser.stationary else 'tracking'
                if stabiliser.on_table:
                    state += ', upright table prior'
                xyz, quat = (' '.join(f'{v:+.3f}' for v in part) for part in (values[:3], values[3:]))
                self.get_logger().info(f'{name} Stabilised: xyz [{xyz}] xyzw [{quat}] {state}')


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
