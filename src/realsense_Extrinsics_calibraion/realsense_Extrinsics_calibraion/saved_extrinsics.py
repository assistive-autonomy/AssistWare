"""Publish the saved camera transform; never run board detection or calibration."""
import json
from pathlib import Path

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster

from .calibration_store import calibration_file
from .charuco_geometry import rigid_transform
from .plane import matrix_to_quaternion


class SavedExtrinsics(Node):
    def __init__(self, *, load_saved=True, reference_file=None, **kwargs):
        self.path = (Path(reference_file).expanduser().resolve()
                     if reference_file is not None else calibration_file())
        self.reference = json.loads(self.path.read_text())
        self.accepted = None
        if load_saved:
            if 'saved_world_link' not in self.reference:
                raise ValueError('No saved camera pose. Run: ros2 launch '
                                 'realsense_Extrinsics_calibraion calibration.launch.py')
            self.accepted = rigid_transform(self.reference['saved_world_link'])
        super().__init__('saved_camera_extrinsics' if load_saved else 'board_camera_calibration',
                         start_parameter_services=False, **kwargs)
        self.world_frame = self.reference.get('world_frame', 'world')
        self.camera_frame = self.reference.get('camera_frame', 'camera_link')
        self.state = 'ready' if load_saved else 'calibrating'
        self.broadcaster = StaticTransformBroadcaster(self)
        self.transform_published = False
        self.status = self.create_publisher(String, '/hardware_bringup/calibration_status', 1)
        self.create_timer(1/30, self.publish_transform)
        if load_saved:
            self.get_logger().info(f'Using saved camera extrinsics: {self.path}')

    def announce(self, state):
        self.state = state
        self.status.publish(String(data=state))

    def publish_transform(self):
        self.status.publish(String(data=self.state))
        if self.accepted is None or self.transform_published:
            return
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id, transform.child_frame_id = self.world_frame, self.camera_frame
        t, q = self.accepted[:3, 3], matrix_to_quaternion(self.accepted[:3, :3])
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = map(float, t)
        transform.transform.rotation.x, transform.transform.rotation.y, transform.transform.rotation.z, transform.transform.rotation.w = map(float, q)
        self.broadcaster.sendTransform(transform)
        self.transform_published = True


def run(node_class, args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = node_class()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(args=None):
    run(SavedExtrinsics, args)
