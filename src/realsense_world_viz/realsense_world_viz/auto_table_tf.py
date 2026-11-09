"""Estimate tabletop plane once from RealSense PointCloud2; broadcast world -> camera_link.

Point clouds are left in their native optical frame; RViz uses TF to display
those points in the table-levelled world frame. Move camera => restart node.
"""

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener

from .plane import (
    fit_plane, rotation_from_table_normal, matrix_to_quaternion, quaternion_to_matrix,
    registered_camera_position,
)


class AutoTableTF(Node):
    def __init__(self):
        super().__init__('auto_table_tf')
        for name, default in (
            ('cloud_topic', '/camera/camera/depth/color/points'),
            ('camera_frame', 'camera_link'),
            ('world_frame', 'world'),
            ('roi_top', 0.50),
            ('roi_bottom', 0.96),
            ('roi_left', 0.08),
            ('roi_right', 0.92),
            ('step_pixels', 5),
            ('min_depth_m', 0.2),
            ('max_depth_m', 3.0),
            ('plane_threshold_m', 0.018),
            ('min_inlier_fraction', 0.30),
            ('yaw_deg', 0.0),
            ('camera_x', 0.0),
            ('camera_y', 0.0),
            ('table_z', 0.0),
            ('camera_height', 0.0),
        ):
            self.declare_parameter(name, default)
        self.registration = {name: float(self.get_param(name))
                             for name in ('camera_x', 'camera_y', 'table_z', 'camera_height')}
        registered_camera_position(1.0, **self.registration)
        if not math.isfinite(float(self.get_param('yaw_deg'))):
            raise ValueError('yaw_deg must be finite')
        self.world_frame = str(self.get_parameter('world_frame').value)
        self.camera_frame = str(self.get_parameter('camera_frame').value)
        self.cloud_topic = str(self.get_parameter('cloud_topic').value)
        if self.camera_frame == self.world_frame:
            raise ValueError('world_frame and camera_frame must differ')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.complete = False
        self.last_attempt = 0.0
        self.create_subscription(PointCloud2, self.cloud_topic, self.on_cloud, qos_profile_sensor_data)
        self.get_logger().info(
            f'Waiting for point cloud on {self.cloud_topic}. '
            'Will fit a dominant tabletop plane in the image LOWER HALF. '
            'Keep table clear and camera stationary for calibration.'
        )

    def get_param(self, name):
        return self.get_parameter(name).value

    def on_cloud(self, msg):
        if self.complete or time.monotonic() - self.last_attempt < 1.0:
            return
        self.last_attempt = time.monotonic()
        try:
            tf = self.buffer.lookup_transform(self.camera_frame, msg.header.frame_id, Time())
        except TransformException as exc:
            self.get_logger().warn(
                f'Waiting for RealSense TF {self.camera_frame} <- {msg.header.frame_id}: {exc}'
            )
            return
        try:
            xyz = self.get_candidate_points(msg)
            rotation = tf.transform.rotation
            r = quaternion_to_matrix(rotation.x, rotation.y, rotation.z, rotation.w)
            translation = tf.transform.translation
            t = np.array([translation.x, translation.y, translation.z], dtype=float)
            candidates_camera = xyz @ r.T + t
            normal, offset, inliers = fit_plane(
                candidates_camera,
                threshold=float(self.get_param('plane_threshold_m')),
                min_fraction=float(self.get_param('min_inlier_fraction')),
            )
            # Plane equation: n_cam dot p_cam == offset.
            # Camera is assumed ABOVE the observed table, so choose n_cam
            # pointing from tabletop toward camera. This makes offset negative.
            if offset > 0:
                normal = -normal
                offset = -offset
            camera_height = -offset
            if not 0.10 <= camera_height <= 3.0:
                raise ValueError(
                    f'Fitted plane implies height {camera_height:.2f}m: '
                    'probably selected the wrong surface. Adjust ROI.'
                )
            r_world_camera = rotation_from_table_normal(
                normal, yaw_deg=float(self.get_param('yaw_deg'))
            )
            qx, qy, qz, qw = matrix_to_quaternion(r_world_camera)
            position = registered_camera_position(camera_height, **self.registration)
            tr = TransformStamped()
            tr.header.stamp = self.get_clock().now().to_msg()
            tr.header.frame_id = self.world_frame
            tr.child_frame_id = self.camera_frame
            tr.transform.translation.x = float(position[0])
            tr.transform.translation.y = float(position[1])
            tr.transform.translation.z = float(position[2])
            tr.transform.rotation.x = float(qx)
            tr.transform.rotation.y = float(qy)
            tr.transform.rotation.z = float(qz)
            tr.transform.rotation.w = float(qw)
            self.broadcaster.sendTransform(tr)
            self.complete = True
            rms = np.sqrt(np.mean((candidates_camera[inliers] @ normal - offset) ** 2))
            pitch = math.degrees(math.atan2(-r_world_camera[2, 0],
                                             math.hypot(r_world_camera[0, 0], r_world_camera[1, 0])))
            roll = math.degrees(math.atan2(r_world_camera[2, 1], r_world_camera[2, 2]))
            yaw = math.degrees(math.atan2(r_world_camera[1, 0], r_world_camera[0, 0]))
            self.get_logger().info(
                f'TABLE CALIBRATED: {int(inliers.sum())}/{len(inliers)} plane inliers, '
                f'RMS={1000*rms:.1f} mm, camera height over tabletop={camera_height:.3f} m. '
                f'Publishing {self.world_frame} -> {self.camera_frame} on /tf_static.'
            )
            self.get_logger().info(
                f'Camera pose in world: xyz=({position[0]:.6f},{position[1]:.6f},{position[2]:.6f}) m, '
                f'RPY=({roll:.1f},{pitch:.1f},{yaw:.1f}) degrees. '
                'Table fitting supplies tilt; XY position and heading use the configured survey.'
            )
            self.get_logger().info('RViz: Fixed Frame = world. Restart launch after moving camera.')
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.get_logger().warn(f'Table fitting failed: {exc}')
        except Exception as exc:
            self.get_logger().error(f'Unexpected calibration error: {type(exc).__name__}: {exc}')

    def get_candidate_points(self, msg):
        """Read only XYZ, crop organized cloud to lower image to favor tabletop."""
        xyz = point_cloud2.read_points_numpy(msg, field_names=['x', 'y', 'z'], skip_nans=False)
        if msg.height > 1 and len(xyz) == msg.width * msg.height:
            # Organized point cloud matches image row/column order.
            xyz = xyz.reshape(msg.height, msg.width, 3)
            top = int(float(self.get_param('roi_top')) * msg.height)
            bottom = int(float(self.get_param('roi_bottom')) * msg.height)
            left = int(float(self.get_param('roi_left')) * msg.width)
            right = int(float(self.get_param('roi_right')) * msg.width)
            if not (0 <= top < bottom <= msg.height and 0 <= left < right <= msg.width):
                raise ValueError('Invalid table ROI fractions')
            step = max(1, int(self.get_param('step_pixels')))
            xyz = xyz[top:bottom:step, left:right:step, :].reshape(-1, 3)
        else:
            self.get_logger().warn(
                'Point cloud is unorganized; cannot apply image ROI. '
                'Fitting the dominant plane in all points; may select a wall.'
            )
            xyz = xyz[::max(1, int(self.get_param('step_pixels')))]
        valid = np.isfinite(xyz).all(axis=1)
        # Camera optical convention: Z is positive forward/depth.
        depth = xyz[:, 2]
        valid &= (depth > float(self.get_param('min_depth_m')))
        valid &= (depth < float(self.get_param('max_depth_m')))
        xyz = xyz[valid]
        if len(xyz) > 6000:
            rng = np.random.default_rng(73)
            xyz = xyz[rng.choice(len(xyz), 6000, replace=False)]
        if len(xyz) < 200:
            raise ValueError(f'Too few valid tabletop candidates: {len(xyz)}')
        return xyz.astype(np.float64)


def main(args=None):
    rclpy.init(args=args)
    node = AutoTableTF()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # SIGINT can close the ROS context while a cloud message is being taken.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
