"""Exercise ROS messages, acquisition-time TF, projection and loss without a camera."""
from types import SimpleNamespace
import numpy as np
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Header
from geometry_msgs.msg import TransformStamped
from realsense_object_tracker.node import Tracker


class Tensor:
    def __init__(self, value):
        self.value = value
    def cpu(self):
        return self
    def numpy(self):
        return self.value


class Publisher:
    def __init__(self):
        self.messages = []
    def publish(self, msg):
        self.messages.append(msg)


def test_world_pipeline_and_loss(monkeypatch):
    model = SimpleNamespace(predict=lambda *a, **kw: [SimpleNamespace(
        masks=SimpleNamespace(data=Tensor(np.ones((1, 60, 80), np.uint8))),
        boxes=SimpleNamespace(conf=Tensor(np.array([.9]))))])
    def load(self, target):
        self.models[target] = (model, [41])
    monkeypatch.setattr(Tracker, 'load_model', load)
    rclpy.init()
    node = Tracker()
    try:
        for name in ('cloud_pub', 'pose_pub', 'vector_pub', 'marker_pub', 'status_pub'):
            setattr(node, name, Publisher())
        stamp = node.get_clock().now().to_msg()
        header = Header(stamp=stamp, frame_id='color_optical')
        tf = TransformStamped(header=Header(stamp=stamp, frame_id='world'), child_frame_id='color_optical')
        tf.transform.translation.x = 1.
        tf.transform.rotation.w = 1.
        node.buffer.set_transform_static(tf, 'test')
        rgb = Image(header=header, width=80, height=60, encoding='rgb8', step=240,
                    data=np.zeros((60, 80, 3), np.uint8).tobytes())
        depth = Image(header=header, width=80, height=60, encoding='16UC1', step=160,
                      data=np.full((60, 80), 1000, dtype='<u2').tobytes())
        info = CameraInfo(header=header, width=80, height=60,
                          k=[100., 0., 40., 0., 100., 30., 0., 0., 1.])
        node.process(rgb, depth, info)
        pose = node.pose_pub.messages[-1]
        assert pose.header.frame_id == 'world'
        assert pose.header.stamp == stamp
        assert abs(pose.pose.position.x-1.) < .02
        assert abs(pose.pose.position.z-1.) < 1e-6
        cloud = node.cloud_pub.messages[-1]
        xyz = np.frombuffer(cloud.data, dtype='<f4').reshape(-1, 3)
        assert len(xyz) > 40 and np.allclose(xyz[:, 2], 1.)
        assert np.isnan(node.vector_pub.messages[-1].data[3:]).all()
        # Lost detections cannot republish the previous pose.
        model.predict = lambda *a, **kw: [SimpleNamespace(masks=None)]
        node.process(rgb, depth, info)
        assert len(node.pose_pub.messages) == 1
        node.last_success -= 1.
        node.watchdog()
        assert node.status_pub.messages[-1].data == 'lost'
        assert node.cloud_pub.messages[-1].width == 0
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()
