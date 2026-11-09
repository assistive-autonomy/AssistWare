"""Low-overhead ROS2 PointCloud2 frequency and size monitor."""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2


class Monitor(Node):
    def __init__(self):
        super().__init__('cloud_monitor')
        self.declare_parameter('cloud_topic', '/camera/camera/depth/color/points')
        self.topic = str(self.get_parameter('cloud_topic').value)
        self.n = 0
        self.latest = None
        self.last = time.monotonic()
        self.create_subscription(PointCloud2, self.topic, self.on_cloud, qos_profile_sensor_data)
        self.create_timer(3.0, self.report)
        self.get_logger().info(f'Monitoring {self.topic}')

    def on_cloud(self, msg):
        self.n += 1
        self.latest = (msg.width, msg.height, msg.header.frame_id)

    def report(self):
        elapsed = max(1e-6, time.monotonic() - self.last)
        if self.latest and self.n:
            w, h, frame = self.latest
            self.get_logger().info(f'{self.n / elapsed:.1f}Hz, {w}x{h} point slots, frame={frame}')
        else:
            self.get_logger().warn(f'No cloud messages on {self.topic}')
        self.n = 0
        self.last = time.monotonic()


def main(args=None):
    rclpy.init(args=args)
    node = Monitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
