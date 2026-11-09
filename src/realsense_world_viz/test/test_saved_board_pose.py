"""Daily startup needs no board; explicit capture saves the next startup pose."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.context import Context
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger

from realsense_world_viz import board_tf


def pose(xyz, rotation=(.1, -.2, .3)):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(rotation, dtype=float))[0]
    result[:3, 3] = xyz
    return result


@pytest.fixture
def node_factory(tmp_path, monkeypatch):
    context = Context()
    rclpy.init(context=context, domain_id=99)
    nodes, sent = [], []
    identity = TransformStamped()
    identity.transform.rotation.w = 1.
    monkeypatch.setattr(board_tf, 'Buffer', lambda **_: SimpleNamespace(
        lookup_transform=lambda *_: identity))
    monkeypatch.setattr(board_tf, 'TransformListener', lambda *_: SimpleNamespace(unregister=lambda: None))
    monkeypatch.setattr(board_tf, 'TransformBroadcaster', lambda *_: SimpleNamespace(sendTransform=sent.append))

    saved = pose([.72, .15, .59])
    moved = pose([.78, .19, .62], (.12, -.18, .35))
    observation = pose([.1, -.2, .9], (.3, -.1, .2))
    reference = dict(
        world_frame='world', camera_frame='camera_link', saved_world_link=saved.tolist(),
        baseline_world_link=saved.tolist(), world_board=(moved @ observation).tolist(),
        board=dict(markers_x=3, markers_y=3, marker_length=.088, marker_separation=.026),
    )
    target = tmp_path / 'board_reference.json'
    target.write_text(json.dumps(reference))

    def create(recalibrate=False, symlink=False):
        path = tmp_path / 'installed_reference.json' if symlink else target
        if symlink:
            path.symlink_to(target)
        node = board_tf.BoardTF(
            context=context, use_global_arguments=False,
            parameter_overrides=[Parameter('reference_file', value=str(path)),
                                 Parameter('recalibrate', value=recalibrate),
                                 Parameter('sample_count', value=15)],
        )
        nodes.append(node)
        return node, path

    yield SimpleNamespace(create=create, saved=saved, moved=moved, observation=observation,
                          reference=reference, target=target, sent=sent)
    for node in nodes:
        node.destroy_node()
    context.try_shutdown()


def camera_topics(node):
    return [subscription.topic_name for subscription in node.subscriptions
            if subscription.topic_name.startswith('/camera/')]


def test_normal_startup_uses_saved_pose_without_board_or_detection(node_factory, monkeypatch):
    def no_detector(**_):
        pytest.fail('Saved startup must not initialize board detection')

    monkeypatch.setattr(board_tf.MarkerGridGeometry, 'grid', no_detector)
    original_file = node_factory.target.read_bytes()
    node, _ = node_factory.create()
    np.testing.assert_array_equal(node.accepted, node_factory.saved)
    assert node.state == 'ready'
    assert not camera_topics(node)
    assert not node.capturing
    node.observe()  # No image, camera info, board or pose estimation is needed.
    node.publish_transform()
    assert node_factory.sent[-1].header.frame_id == 'world'
    assert node_factory.sent[-1].child_frame_id == 'camera_link'
    np.testing.assert_allclose(board_tf.transform_matrix(node_factory.sent[-1].transform),
                               node_factory.saved, atol=1e-12)
    assert node_factory.target.read_bytes() == original_file


def test_explicit_capture_persists_pose_through_installed_symlink_and_stops(node_factory, monkeypatch):
    calls = []

    def detect(*_):
        calls.append(True)
        return dict(transform=node_factory.observation.copy(), rms_px=.2)

    monkeypatch.setattr(board_tf.MarkerGridGeometry, 'grid', lambda **_: SimpleNamespace(detect=detect))
    node, installed = node_factory.create(recalibrate=True, symlink=True)
    assert node.accepted is None and node.capturing
    assert len(camera_topics(node)) == 2
    monkeypatch.setattr(node.bridge, 'imgmsg_to_cv2', lambda *_: np.zeros((120, 160, 3), np.uint8))
    info = CameraInfo(width=160, height=120, distortion_model='plumb_bob')
    info.header.frame_id = 'camera_color_optical_frame'
    info.k = [100., 0., 80., 0., 100., 60., 0., 0., 1.]
    info.d = [0.] * 5
    node.info = info
    for _ in range(15):
        node.image = Image(width=160, height=120, encoding='bgr8')
        node.image.header.frame_id = info.header.frame_id
        node.image.header.stamp = node.get_clock().now().to_msg()
        node.observe()

    assert len(calls) == 15
    np.testing.assert_allclose(node.accepted, node_factory.moved, atol=1e-12)
    saved = json.loads(node_factory.target.read_text())
    np.testing.assert_allclose(saved['saved_world_link'], node_factory.moved, atol=1e-12)
    assert saved['world_board'] == node_factory.reference['world_board']
    assert installed.is_symlink(), 'Saving must update the source, not replace its install symlink'
    assert node.state == 'ready' and not node.capturing
    assert not camera_topics(node)
    node.image = node.info = None  # Removing the board must not pause live tracking.
    node.observe()
    assert len(calls) == 15 and node.state == 'ready'
    restarted, _ = node_factory.create()
    np.testing.assert_allclose(restarted.accepted, node_factory.moved, atol=1e-12)
    assert not restarted.capturing and not camera_topics(restarted)


def test_recalibration_service_explicitly_starts_capture_from_saved_mode(node_factory, monkeypatch):
    node, _ = node_factory.create()
    monkeypatch.setattr(board_tf.MarkerGridGeometry, 'grid', lambda **_: SimpleNamespace(detect=lambda *_: None))
    response = node.recalibrate(Trigger.Request(), Trigger.Response())
    assert response.success
    assert node.accepted is None and node.capturing
    assert node.state == 'calibrating'
    assert len(camera_topics(node)) == 2
    node.recalibrate(Trigger.Request(), Trigger.Response())
    assert len(camera_topics(node)) == 2  # Repeated requests must not duplicate subscriptions.
