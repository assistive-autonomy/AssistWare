"""Measured RGB-D positions and loss handling for both manually selected objects."""
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.clock import ClockType
from rclpy.context import Context
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

from realsense_object_tracker import node as tracker_module
from realsense_object_tracker.object_config import DEFAULT_OBJECTS


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class Masks:
    def __init__(self, count=2):
        self.output = np.zeros((count, 60, 80), dtype=bool)
        self.output[:, 20:40, 10:30] = True
        if count > 1:
            self.output[1] = False
            self.output[1, 20:40, 50:70] = True
        self.frames = []

    def process(self, rgb, boxes):
        self.frames.append(rgb.copy())
        return self.output.copy()

    def reset(self):
        pass


def inputs(seconds, encoding='16UC1'):
    header = Header(stamp=Time(seconds=seconds).to_msg(), frame_id='color_optical')
    pixels = np.zeros((60, 80, 3), np.uint8)
    pixels[:] = [9, 18, 27]
    depth = np.ones((60, 80), dtype=np.float32)
    depth[:, 40:] = .8
    if encoding == '16UC1':
        depth = np.round(depth * 1000).astype('<u2')
    return (Image(header=header, width=80, height=60, encoding='rgb8', step=240,
                  data=pixels.tobytes()),
            Image(header=header, width=80, height=60, encoding=encoding, step=depth.strides[0],
                  data=depth.tobytes()),
            CameraInfo(header=header, width=80, height=60,
                       k=[100., 0., 40., 0., 100., 30., 0., 0., 1.]))


@pytest.fixture
def tracker_env(monkeypatch, tmp_path, request):
    context = Context()
    rclpy.init(context=context, domain_id=99)
    objects = getattr(request, 'param', DEFAULT_OBJECTS)
    config = tmp_path / 'objects.yaml'
    config.write_text('objects: '+str(list(objects)))
    masks = Masks(len(objects))
    monkeypatch.setattr(tracker_module, 'ManualMasks', lambda _: masks)
    node = tracker_module.Tracker(context=context, use_global_arguments=False, parameter_overrides=[
        Parameter('display', value=False),
        Parameter('objects_file', value=str(config)),
        Parameter('camera_boxes', value=[10, 20, 20, 20]*len(objects)),
        Parameter('erosion', value=1),
    ])
    now = [10.1]
    monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(
        now=lambda: Time(seconds=now[0], clock_type=ClockType.ROS_TIME)))
    topics = {name: {suffix: pub.topic_name for suffix, pub in pubs.items()}
              for name, pubs in node.publishers_by_object.items()}
    for name, pubs in node.publishers_by_object.items():
        node.publishers_by_object[name] = {suffix: Publisher() for suffix in pubs}
    tf = TransformStamped(header=Header(frame_id='world'), child_frame_id='color_optical')
    tf.transform.translation.x = 1.
    tf.transform.rotation.w = 1.
    node.buffer.set_transform_static(tf, 'test')
    queries = []
    lookup = node.buffer.lookup_transform

    def recorded_lookup(target, source, stamp, **kwargs):
        queries.append((target, source, stamp.nanoseconds))
        return lookup(target, source, stamp, **kwargs)

    monkeypatch.setattr(node.buffer, 'lookup_transform', recorded_lookup)
    yield SimpleNamespace(node=node, now=now, masks=masks, tf=tf, topics=topics, queries=queries)
    node.close()
    node.destroy_node()
    context.try_shutdown()


@pytest.mark.parametrize('depth_encoding', ['16UC1', '32FC1'])
def test_two_objects_keep_measured_projection_topics_stamps_and_unknown_orientation(tracker_env, depth_encoding):
    env, node = tracker_env, tracker_env.node
    messages = inputs(10., depth_encoding)
    node.process(*messages)
    expected = {'tea_cup': [.79, -.01, 1.], 'tea_infuser': [1.152, -.008, .8]}
    for name, position in expected.items():
        pubs = node.publishers_by_object[name]
        assert env.topics[name]['pose'] == f'/object_tracker/{name}/pose'
        assert env.topics[name]['points'] == f'/object_tracker/{name}/points'
        assert env.topics[name]['xyz_pitch_roll_yaw'] == f'/object_tracker/{name}/xyz_pitch_roll_yaw'
        pose = pubs['pose'].messages[-1]
        assert pose.header.frame_id == 'world' and pose.header.stamp == messages[0].header.stamp
        np.testing.assert_allclose([pose.pose.position.x, pose.pose.position.y, pose.pose.position.z], position, atol=1e-6)
        assert pose.pose.orientation.w == 1.
        vector = pubs['xyz_pitch_roll_yaw'].messages[-1]
        np.testing.assert_allclose(vector.data[:3], position, atol=1e-6)
        assert np.isnan(vector.data[3:]).all()
        cloud = pubs['points'].messages[-1]
        assert cloud.header == pose.header and cloud.width >= 40
        xyz = np.frombuffer(cloud.data, dtype='<f4').reshape(-1, 3)
        np.testing.assert_allclose(np.median(xyz, axis=0), position, atol=1e-6)
    assert env.queries == [('world', 'color_optical', 10_000_000_000)]
    np.testing.assert_array_equal(env.masks.frames[-1][0, 0], [9, 18, 27])


def test_empty_masks_never_republish_old_poses_and_watchdog_clears_each_object(tracker_env):
    env, node = tracker_env, tracker_env.node
    node.process(*inputs(10.))
    env.masks.output[:] = False
    node.process(*inputs(10.05))
    for name, pubs in node.publishers_by_object.items():
        assert len(pubs['pose'].messages) == 1
        node.last_success[name] -= node.p['lost_timeout'] + 1.
    node.watchdog()
    for pubs in node.publishers_by_object.values():
        assert pubs['status'].messages[-1].data == 'lost'
        assert pubs['points'].messages[-1].width == 0
        assert pubs['centre_marker'].messages[-1].action == Marker.DELETE
        assert len(pubs['pose'].messages) == 1


def test_losing_one_object_does_not_stop_other_object(tracker_env):
    env, node = tracker_env, tracker_env.node
    env.masks.output[0] = False
    node.process(*inputs(10.))
    assert not node.publishers_by_object['tea_cup']['pose'].messages
    assert len(node.publishers_by_object['tea_infuser']['pose'].messages) == 1


@pytest.mark.parametrize('selection_finished_s', [10.1, 11.])
def test_selection_initializes_frozen_frame_but_only_fresh_depth_is_published(
        tracker_env, monkeypatch, selection_finished_s):
    env, node = tracker_env, tracker_env.node
    boxes = node.boxes
    node.boxes = None

    def delayed_selection(rgb, window, objects):
        np.testing.assert_array_equal(rgb[0, 0], [9, 18, 27])
        env.now[0] = selection_finished_s
        return boxes

    monkeypatch.setattr(tracker_module, 'select_boxes', delayed_selection)
    node.process(*inputs(10.))
    assert len(env.masks.frames) == 1
    assert not env.queries  # No old world transform/depth is used after selection.
    assert all(not pubs['pose'].messages for pubs in node.publishers_by_object.values())
    node.process(*inputs(selection_finished_s-.05))
    assert all(len(pubs['pose'].messages) == 1 for pubs in node.publishers_by_object.values())


@pytest.mark.parametrize('tracker_env', [('apple',), ('tea_cup', 'tea_infuser', 'apple'),
    tuple('object_'+str(i) for i in range(10))], indirect=True)
def test_configured_objects_each_publish_matched_xyz_and_independent_topics(tracker_env):
    node = tracker_env.node
    node.process(*inputs(10.))
    assert tuple(node.publishers_by_object) == node.objects
    assert len(node.colors) == len(node.objects)
    for name, pubs in node.publishers_by_object.items():
        assert tracker_env.topics[name]['pose'] == f'/object_tracker/{name}/pose'
        assert len(pubs['pose'].messages) == 1
        assert pubs['points'].messages[-1].width >= 40
        assert pubs['pose'].messages[-1].header.frame_id == 'world'


@pytest.mark.parametrize('tracker_env', [('apple',), tuple('object_'+str(i) for i in range(10))], indirect=True)
@pytest.mark.parametrize('processing_s,publish', [(.3, True), (.61, False)])
def test_slow_masks_keep_original_capture_and_only_publish_within_bounded_output_age(
        tracker_env, monkeypatch, processing_s, publish):
    env, node = tracker_env, tracker_env.node
    env.now[0] = 10.02
    process = env.masks.process

    def slow_masks(rgb, boxes):
        masks = process(rgb, boxes)
        env.now[0] += processing_s
        return masks

    monkeypatch.setattr(env.masks, 'process', slow_masks)
    node.process(*inputs(10.))
    assert node.output_max_age <= .6
    assert all(len(pubs['pose'].messages) == int(publish) for pubs in node.publishers_by_object.values())
    if publish:
        assert len(env.queries) == 1
        for pubs in node.publishers_by_object.values():
            assert pubs['pose'].messages[-1].header.stamp == Time(seconds=10.).to_msg()
    else:
        assert not env.queries


def test_old_acquisition_is_rejected_before_mask_work(tracker_env, monkeypatch):
    env, node = tracker_env, tracker_env.node
    env.now[0] = 10.3
    monkeypatch.setattr(env.masks, 'process', lambda *_: pytest.fail('Stale input must not be processed'))
    node.process(*inputs(10.))
    assert all(not pubs['pose'].messages for pubs in node.publishers_by_object.values())
