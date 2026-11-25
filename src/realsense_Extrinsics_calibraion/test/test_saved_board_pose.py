"""Calibration saves once; the next hardware launch reads exactly that camera pose."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.context import Context
from rclpy.time import Time
from tf2_ros import Buffer
from sensor_msgs.msg import CameraInfo, Image

from realsense_Extrinsics_calibraion import board_tf, calibration_store, saved_extrinsics


def pose(xyz, rotation=(.1, -.2, .3)):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(rotation, dtype=float))[0]
    result[:3, 3] = xyz
    return result


@pytest.fixture
def nodes(tmp_path, monkeypatch):
    context = Context()
    rclpy.init(context=context, domain_id=99)
    created, sent = [], []
    identity = TransformStamped()
    identity.transform.rotation.w = 1.
    monkeypatch.setattr(board_tf, 'Buffer', lambda **_: SimpleNamespace(
        lookup_transform=lambda *_: identity))
    monkeypatch.setattr(board_tf, 'TransformListener', lambda *_: SimpleNamespace(unregister=lambda: None))
    monkeypatch.setattr(saved_extrinsics, 'StaticTransformBroadcaster', lambda *_: SimpleNamespace(sendTransform=sent.append))
    saved = pose([.72, .15, .59])
    moved = pose([.78, .19, .62], (.12, -.18, .35))
    observation = pose([.1, -.2, .9], (.3, -.1, .2))
    reference = dict(
        world_frame='world', camera_frame='camera_link', saved_world_link=saved.tolist(),
        baseline_world_link=pose([999., 999., 999.]).tolist(),
        world_board=(moved @ observation).tolist(),
        board=dict(markers_x=3, markers_y=3, marker_length=.088, marker_separation=.026),
    )
    target = tmp_path / 'realsense_extrinsics.json'
    target.write_text(json.dumps(reference))
    monkeypatch.setattr(saved_extrinsics, 'calibration_file', lambda: target)

    def create(calibration=False):
        cls = board_tf.BoardTF if calibration else saved_extrinsics.SavedExtrinsics
        node = cls(context=context, use_global_arguments=False)
        created.append(node)
        return node

    def observe(node, count=30):
        monkeypatch.setattr(node.bridge, 'imgmsg_to_cv2', lambda *_: np.zeros((120, 160, 3), np.uint8))
        info = CameraInfo(width=160, height=120, distortion_model='plumb_bob')
        info.header.frame_id = 'camera_color_optical_frame'
        info.k = [100., 0., 80., 0., 100., 60., 0., 0., 1.]
        info.d = [0.] * 5
        node.info = info
        for _ in range(count):
            node.image = Image(width=160, height=120, encoding='bgr8')
            node.image.header.frame_id = info.header.frame_id
            node.image.header.stamp = node.get_clock().now().to_msg()
            node.observe()

    yield SimpleNamespace(create=create, observe=observe, saved=saved, moved=moved,
                          observation=observation, reference=reference, target=target, sent=sent)
    for node in created:
        node.destroy_node()
    context.try_shutdown()


def test_hardware_publisher_uses_saved_pose_without_board_services_or_detection(nodes, monkeypatch):
    def forbidden(**_):
        pytest.fail('Hardware startup must not initialize board detection')

    monkeypatch.setattr(board_tf.MarkerGridGeometry, 'grid', forbidden)
    original = nodes.target.read_bytes()
    node = nodes.create()
    np.testing.assert_array_equal(node.accepted, nodes.saved)
    assert node.state == 'ready'
    assert not list(node.subscriptions)
    assert all(service.srv_name.endswith('/get_type_description') for service in node.services)
    assert not node.has_parameter('recalibrate')
    node.publish_transform()
    assert nodes.sent[-1].header.frame_id == 'world'
    assert nodes.sent[-1].child_frame_id == 'camera_link'
    np.testing.assert_allclose(board_tf.transform_matrix(nodes.sent[-1].transform), nodes.saved, atol=1e-12)
    assert nodes.target.read_bytes() == original
    for _ in range(5):
        node.publish_transform()
    assert len(nodes.sent) == 1, 'A fixed extrinsic must be broadcast statically only once'
    buffer = Buffer()
    buffer.set_transform_static(nodes.sent[0], 'saved_camera_extrinsics')
    stamp = Time.from_msg(nodes.sent[0].header.stamp).nanoseconds
    for offset in (-3_000_000_000, 3_000_000_000):
        transform = buffer.lookup_transform('world', 'camera_link', Time(nanoseconds=stamp + offset))
        np.testing.assert_allclose(board_tf.transform_matrix(transform.transform), nodes.saved, atol=1e-12)


def test_calibration_always_captures_then_next_hardware_start_reads_new_saved_pose(nodes, monkeypatch):
    calls = []

    def detect(*_):
        calls.append(True)
        return dict(transform=nodes.observation.copy(), rms_px=.2)

    monkeypatch.setattr(board_tf.MarkerGridGeometry, 'grid', lambda **_: SimpleNamespace(detect=detect))
    node = nodes.create(calibration=True)
    assert node.accepted is None and node.capturing
    assert len(list(node.subscriptions)) == 2
    assert all(service.srv_name.endswith('/get_type_description') for service in node.services)
    assert not node.has_parameter('recalibrate')
    node.publish_transform()
    assert not nodes.sent, 'The old pose must not be published while collecting a fresh calibration'
    nodes.observe(node)
    assert len(calls) == 30
    np.testing.assert_allclose(node.accepted, nodes.moved, atol=1e-12)
    saved = json.loads(nodes.target.read_text())
    np.testing.assert_allclose(saved['saved_world_link'], nodes.moved, atol=1e-12)
    assert saved['world_board'] == nodes.reference['world_board']
    assert saved['baseline_world_link'] == nodes.reference['baseline_world_link']
    assert node.state == 'ready' and not node.capturing
    assert not list(node.subscriptions)
    node.observe()
    assert len(calls) == 30
    node.publish_transform()
    node.publish_transform()
    assert len(nodes.sent) == 1
    np.testing.assert_allclose(board_tf.transform_matrix(nodes.sent[0].transform), nodes.moved, atol=1e-12)
    hardware = nodes.create()
    assert hardware.path == node.path
    hardware.publish_transform()
    np.testing.assert_allclose(board_tf.transform_matrix(nodes.sent[-1].transform), nodes.moved, atol=1e-12)


def test_no_board_preserves_saved_pose_and_never_announces_ready(nodes, monkeypatch):
    monkeypatch.setattr(board_tf.MarkerGridGeometry, 'grid', lambda **_: SimpleNamespace(detect=lambda *_: None))
    original = nodes.target.read_bytes()
    node = nodes.create(calibration=True)
    nodes.observe(node)
    assert node.state == 'waiting_for_board' and node.accepted is None
    assert nodes.target.read_bytes() == original


def test_failed_save_keeps_previous_file_and_does_not_publish_unsaved_pose(nodes, monkeypatch):
    monkeypatch.setattr(board_tf.MarkerGridGeometry, 'grid', lambda **_: SimpleNamespace(
        detect=lambda *_: dict(transform=nodes.observation.copy(), rms_px=.2)))
    original = nodes.target.read_bytes()
    monkeypatch.setattr(calibration_store.os, 'replace', lambda *_: (_ for _ in ()).throw(OSError('write failed')))
    node = nodes.create(calibration=True)
    nodes.observe(node)
    assert node.state == 'calibrating' and node.accepted is None and node.capturing
    assert nodes.target.read_bytes() == original
    assert list(nodes.target.parent.iterdir()) == [nodes.target]


def test_missing_saved_pose_does_not_fall_back_to_old_baseline(nodes):
    reference = dict(nodes.reference)
    reference.pop('saved_world_link')
    nodes.target.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match='calibration.launch.py'):
        nodes.create()


def test_persistent_file_is_seeded_only_once_and_survives_package_config_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path / 'home')
    package = tmp_path / 'package'
    (package / 'config').mkdir(parents=True)
    source = package / 'config/board_reference.json'
    source.write_text(json.dumps({'saved_world_link': 'original'}))
    monkeypatch.setattr(calibration_store, 'get_package_share_directory', lambda _: str(package))
    path = calibration_store.calibration_file()
    assert path == tmp_path / 'home/.config/AssistWare/realsense_extrinsics.json'
    calibration_store.save_reference(path, {'saved_world_link': 'new calibration'})
    source.write_text(json.dumps({'saved_world_link': 'old package config'}))
    assert calibration_store.calibration_file() == path
    assert json.loads(path.read_text()) == {'saved_world_link': 'new calibration'}
