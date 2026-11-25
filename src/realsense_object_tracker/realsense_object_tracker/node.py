"""Manually selected RGB foregrounds, projected through acquisition-time world TF."""
import json
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from message_filters import Subscriber, ApproximateTimeSynchronizer
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header, Float64MultiArray, MultiArrayDimension, String
from tf2_ros import Buffer, TransformListener, TransformException
from visualization_msgs.msg import Marker

from .geometry import masked_points, transform_points, CentreTrack
from .manual_masks import ManualMasks, select_boxes
from .object_config import colors_for, load_objects

WINDOW = 'RealSense | Direct point cloud'


class Tracker(Node):
    def __init__(self, **kwargs):
        super().__init__('object_tracker', **kwargs)
        self.objects = load_objects(self.declare_parameter('objects_file', '').value)
        self.colors = colors_for(self.objects)
        defaults = dict(rgb_topic='/camera/camera/color/image_raw',
                        depth_topic='/camera/camera/aligned_depth_to_color/image_raw',
                        info_topic='/camera/camera/color/camera_info', world_frame='world',
                        display=True, rate_hz=15., camera_boxes=[0]*(4*len(self.objects)),
                        sync_slop=.035, max_age=.25, depth_stride=2, min_points=40,
                        min_depth=.15, max_depth=3., erosion=3,
                        smoothing_tau=.12, lost_timeout=.6, association_gate=.20)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if (self.p['depth_stride'] < 1 or self.p['min_points'] < 3
                or self.p['lost_timeout'] <= 0 or self.p['smoothing_tau'] < 0
                or not 0 < self.p['rate_hz'] <= 60):
            raise ValueError('Invalid sampling, tracking or frame rate parameters')
        # Keep acquisition strict, but allow bounded processing time for many objects.
        self.output_max_age = min(.6, self.p['lost_timeout'])
        cv2.setNumThreads(1)
        self.display = self.p['display']
        values = np.asarray(self.p['camera_boxes'])
        if values.size != 4*len(self.objects) or np.any(values < 0):
            raise ValueError('camera_boxes must contain XYWH for each configured object, in order')
        self.boxes = ([np.array([x, y, x+w, y+h], dtype=np.float32) if w and h else None
                       for x, y, w, h in values.reshape(len(self.objects), 4)] if values.any() else None)
        if not self.display and self.boxes is None:
            raise ValueError('Hidden preview requires camera_boxes in the parameter file')
        self.masks = ManualMasks(self.objects)
        self.tracks = {name: CentreTrack(self.p['smoothing_tau'], self.p['lost_timeout'],
                                        self.p['association_gate']) for name in self.objects}
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.publishers_by_object = {name: {
            suffix: self.create_publisher(kind, f'/object_tracker/{name}/{suffix}', 1)
            for kind, suffix in ((PointCloud2, 'points'), (PoseStamped, 'pose'),
                                (Float64MultiArray, 'xyz_pitch_roll_yaw'), (Marker, 'centre_marker'),
                                (String, 'status'), (String, 'metrics'))} for name in self.objects}
        self.pending = None
        self.calibration_ready = True
        self.calibration_generation = 0
        self.calibration_valid_after_ns = 0
        self.create_subscription(String, '/hardware_bringup/calibration_status', self.calibration, 1)
        self.subs = [Subscriber(self, typ, self.p[key], qos_profile=qos_profile_sensor_data)
                     for typ, key in ((Image, 'rgb_topic'), (Image, 'depth_topic'), (CameraInfo, 'info_topic'))]
        self.sync = ApproximateTimeSynchronizer(self.subs, queue_size=3, slop=self.p['sync_slop'])
        self.sync.registerCallback(self.receive)
        self.last_success = {name: None for name in self.objects}
        self.reason = {name: 'waiting_for_selection' for name in self.objects}
        self.cleared = {name: False for name in self.objects}
        self.counts = {name: 0 for name in self.objects}
        self.metrics_since = time.monotonic()
        self.shape = None
        self.create_timer(.1, self.watchdog)
        self.get_logger().info('Direct point cloud: draw '+', '.join(self.objects)+'. Enter accepts; R redraws; Q hides preview.')

    def calibration(self, message):
        ready = message.data == 'ready'
        if ready != self.calibration_ready:
            self.calibration_valid_after_ns = self.get_clock().now().nanoseconds
        if self.calibration_ready and not ready:
            self.calibration_generation += 1
            self.pending = None
            self.reset_centres('calibrating')
        self.calibration_ready = ready

    def reset_centres(self, reason):
        for name, track in self.tracks.items():
            track.centre = track.stamp = None
            self.last_success[name] = None
            self.cleared[name] = False
            self.reason[name] = reason

    def redraw(self):
        self.boxes = None
        self.masks.reset()
        self.reset_centres('waiting_for_selection')
        self.watchdog()

    def receive(self, rgb, depth, info):
        if (self.calibration_ready
                and Time.from_msg(rgb.header.stamp).nanoseconds >= self.calibration_valid_after_ns):
            self.pending = (rgb, depth, info)

    @staticmethod
    def image_array(msg, dtype, channels=1):
        dtype = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
        shape = (msg.height, msg.width, channels) if channels > 1 else (msg.height, msg.width)
        strides = (msg.step, dtype.itemsize*channels, dtype.itemsize) if channels > 1 else (msg.step, dtype.itemsize)
        return np.ndarray(shape, dtype=dtype, buffer=msg.data, strides=strides)

    def process(self, rgb, depth_msg, info):
        stamp = Time.from_msg(rgb.header.stamp)
        generation = self.calibration_generation
        age = (self.get_clock().now()-stamp).nanoseconds/1e9
        if (not self.calibration_ready or stamp.nanoseconds < self.calibration_valid_after_ns
                or not -.05 <= age <= self.p['max_age']):
            return
        if rgb.encoding not in ('rgb8', 'bgr8') or depth_msg.encoding not in ('16UC1', '32FC1'):
            raise ValueError('Use RGB8/BGR8 and aligned 16UC1/32FC1 depth')
        if (rgb.width, rgb.height) != (depth_msg.width, depth_msg.height) or (info.width, info.height) != (rgb.width, rgb.height):
            raise ValueError('RGB, aligned depth and intrinsics dimensions must match')
        if not (rgb.header.frame_id == depth_msg.header.frame_id == info.header.frame_id):
            raise ValueError('RGB, aligned depth and CameraInfo must have matching optical frames')
        if info.k[0] <= 0 or info.k[4] <= 0:
            raise ValueError('Invalid camera intrinsics')
        if any(abs(d) > 1e-5 for d in info.d) and info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
            raise ValueError('Unsupported distortion model: '+info.distortion_model)
        pixels = self.image_array(rgb, np.uint8, 3)
        if rgb.encoding == 'bgr8':
            pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        if self.shape is not None and self.shape != pixels.shape:
            if not self.display:
                raise ValueError('Image size changed; select new boxes before continuing')
            self.redraw()
        self.shape = pixels.shape
        selecting = self.boxes is None
        if selecting:
            self.boxes = select_boxes(pixels, WINDOW, self.objects)
            self.get_logger().info('Selected '+', '.join(self.objects)+' XYXY boxes: '+str(
                [box.tolist() if box is not None else None for box in self.boxes]))
        masks = self.masks.process(pixels, self.boxes)
        if masks.shape != (len(self.objects), rgb.height, rgb.width):
            raise ValueError('Masks must match their captured RGB-D image')
        # Selection initializes tracking on its frozen image, never publishes that old depth.
        if (selecting or (self.get_clock().now()-stamp).nanoseconds/1e9 > self.output_max_age
                or not self.calibration_ready or generation != self.calibration_generation):
            return
        depth = self.image_array(depth_msg, np.uint16 if depth_msg.encoding == '16UC1' else np.float32).astype(np.float32)
        if depth_msg.encoding == '16UC1':
            depth *= .001
        tf = self.buffer.lookup_transform(self.p['world_frame'], rgb.header.frame_id, stamp,
                                          timeout=Duration(seconds=.02))
        t, q = tf.transform.translation, tf.transform.rotation
        header = Header(stamp=rgb.header.stamp, frame_id=self.p['world_frame'])
        for name, mask, color in zip(self.objects, masks, self.colors):
            if self.p['erosion'] > 1:
                n = self.p['erosion']
                mask = cv2.erode(mask.astype(np.uint8), np.ones((n, n), np.uint8))
            points = masked_points(depth, mask, info.k, self.p['depth_stride'], self.p['min_depth'],
                                   self.p['max_depth'], self.p['min_points'], info.d)
            self.reason[name] = 'no_valid_foreground_depth'
            if points is None:
                continue
            points = transform_points(points, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
            centre = self.tracks[name].update(np.median(points, axis=0), stamp.nanoseconds/1e9)
            if centre is None:
                self.reason[name] = 'association_rejected'
                continue
            if (self.get_clock().now()-stamp).nanoseconds/1e9 > self.output_max_age:
                continue
            self.publish_target(name, header, points, centre, color)
        if self.display:
            bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            overlay = bgr.copy()
            for mask, color in zip(masks, self.colors):
                overlay[mask.astype(bool)] = color
            preview = cv2.addWeighted(bgr, .65, overlay, .35, 0)
            cv2.putText(preview, 'Direct point cloud | R: redraw, Q: hide', (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1)
            cv2.imshow(WINDOW, preview)

    def publish_target(self, name, header, points, centre, color):
        pubs = self.publishers_by_object[name]
        self.publish_cloud(name, header, points)
        pose = PoseStamped(header=header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, centre)
        pose.pose.orientation.w = 1.  # Placeholder: RGB-D estimates position only.
        pubs['pose'].publish(pose)
        vector = Float64MultiArray()
        vector.layout.dim = [MultiArrayDimension(label='x_m,y_m,z_m,pitch_deg_unknown,roll_deg_unknown,yaw_deg_unknown', size=6, stride=6)]
        vector.data = [*map(float, centre), float('nan'), float('nan'), float('nan')]
        pubs['xyz_pitch_roll_yaw'].publish(vector)
        marker = Marker(header=header, ns='target_centre', id=0, type=Marker.SPHERE, action=Marker.ADD)
        marker.pose = pose.pose
        marker.scale.x = marker.scale.y = marker.scale.z = .025
        marker.color.r, marker.color.g, marker.color.b = [float(v)/255 for v in color[::-1]]
        marker.color.a = 1.
        marker.lifetime = Duration(seconds=self.p['lost_timeout']).to_msg()
        pubs['centre_marker'].publish(marker)
        self.reason[name] = 'tracking'
        self.last_success[name] = time.monotonic()
        self.cleared[name] = False
        self.counts[name] += 1

    def publish_cloud(self, name, header, points):
        points = np.ascontiguousarray(points, dtype='<f4')
        msg = PointCloud2(header=header, height=1, width=len(points), is_dense=True,
                         is_bigendian=False, point_step=12, row_step=12*len(points))
        msg.fields = [PointField(name=axis, offset=i*4, datatype=PointField.FLOAT32, count=1)
                      for i, axis in enumerate('xyz')]
        msg.data = points.tobytes()
        self.publishers_by_object[name]['points'].publish(msg)

    def watchdog(self):
        now = time.monotonic()
        elapsed = now-self.metrics_since
        for name, pubs in self.publishers_by_object.items():
            fresh = (self.calibration_ready and self.last_success[name] is not None
                     and now-self.last_success[name] < self.p['lost_timeout'])
            pubs['status'].publish(String(data='tracking' if fresh else 'lost'))
            if not fresh and not self.cleared[name]:
                header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.p['world_frame'])
                self.publish_cloud(name, header, np.empty((0, 3), np.float32))
                pubs['centre_marker'].publish(Marker(header=header, ns='target_centre', id=0, action=Marker.DELETE))
                self.cleared[name] = True
            if elapsed >= 2:
                pubs['metrics'].publish(String(data=json.dumps(dict(state=self.reason[name],
                    output_fps=round(self.counts[name]/elapsed, 2)))))
                self.counts[name] = 0
        if elapsed >= 2:
            self.metrics_since = now

    def close(self):
        if self.display:
            cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Tracker()
        if node.display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 720)
        while rclpy.ok():
            started = time.monotonic()
            for _ in range(128):
                rclpy.spin_once(node, timeout_sec=0)
            item, node.pending = node.pending, None
            if item is not None:
                try:
                    node.process(*item)
                except (ValueError, cv2.error, TransformException) as exc:
                    node.get_logger().warning(str(exc), throttle_duration_sec=3.)
            if node.display:
                key = cv2.waitKey(1) & 255
                if key in (ord('r'), ord('R')):
                    node.redraw()
                elif key in (ord('q'), ord('Q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    node.close()
                    node.display = False
            remaining = 1/node.p['rate_hz']-(time.monotonic()-started)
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
