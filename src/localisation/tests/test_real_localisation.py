"""Real inputs retain the simulation PoseArray contract without simulator truth."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray
import numpy as np
import pytest
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String


SPEC = importlib.util.spec_from_file_location(
    'real_localisation_under_test', Path(__file__).resolve().parents[1]/'scripts/localisation_node.py')
LOCALISATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOCALISATION)
NAMES = ['plate', 'tea_infuser', 'blue_ceramic_plate', 'tea_cup',
         'release_tea_cup', 'release_tea_infuser']


def vector(pose):
    return np.array([pose.position.x, pose.position.y, pose.position.z,
                     pose.orientation.x, pose.orientation.y, pose.orientation.z,
                     pose.orientation.w])


@pytest.fixture
def node():
    value = LOCALISATION.Localisation.__new__(LOCALISATION.Localisation)
    value.mode, value.echo = 'real', False
    value.stabilisers = {}
    value.names, value.estimates, value.real_points = NAMES.copy(), {}, {}
    value.truth, value.truth_received, value._last_echo = None, None, 0.
    value.truth_message = None
    value.pose_publishers = {source: Mock() for source in (
        'camera', 'clair', 'rgbd_camera', 'rgbd_clair', 'isaac_camera', 'isaac_clair')}
    value.name_publisher = Mock()
    value.get_logger = Mock(return_value=Mock())
    value.now = 100.
    value.get_clock = Mock(return_value=SimpleNamespace(now=lambda:
        SimpleNamespace(nanoseconds=round(value.now*1e9))))
    return value


def payload(stamp=99.):
    sec, nanosec = divmod(round(stamp*1e9), 10**9)
    world_object = np.array([[0., -1., 0., .7], [1., 0., 0., -.3],
                             [0., 0., 1., .05], [0., 0., 0., 1.]])
    return dict(frame_id='world', stamp=dict(sec=sec, nanosec=nanosec), capture_id=1,
                objects=dict(tea_cup=dict(T_world_obj=world_object.tolist(),
                    # A real adapter must use the already registered world pose.
                    T_cam_obj=np.full((4, 4), 999.).tolist(), size_m=[.08, .08, .094])))


def predict(node, data, now=10.):
    with patch.object(LOCALISATION.time, 'monotonic', return_value=now):
        node._real_predictions(String(data=json.dumps(data)))


def output(node, source='camera'):
    return node.pose_publishers[source].publish.call_args.args[0]


def cloud(points, stamp=99., frame='world'):
    sec, nanosec = divmod(round(stamp*1e9), 10**9)
    return point_cloud2.create_cloud_xyz32(
        Header(frame_id=frame, stamp=Time(sec=sec, nanosec=nanosec)),
        np.asarray(points, dtype=np.float32).reshape(-1, 3))


def observe(node, message, name='tea_cup', now=10.):
    with patch.object(LOCALISATION.time, 'monotonic', return_value=now):
        node._real_cloud(message, name)


def test_real_f2g_uses_world_pose_once_and_preserves_capture_stamp_and_scene_order(node):
    predict(node, payload(99.25))
    result = output(node)
    assert result.header.frame_id == 'world'
    assert result.header.stamp == Time(sec=99, nanosec=250000000)
    assert len(result.poses) == len(NAMES)
    cup = vector(result.poses[NAMES.index('tea_cup')])
    np.testing.assert_allclose(cup[:3], [.7, -.3, .05])
    np.testing.assert_allclose(cup[3:], [0., 0., 2**-.5, 2**-.5])
    assert all(np.isnan(vector(pose)).all() for index, pose in enumerate(result.poses)
               if NAMES[index] != 'tea_cup')
    for source in ('clair', 'rgbd_clair', 'isaac_camera', 'isaac_clair'):
        node.pose_publishers[source].publish.assert_not_called()


@pytest.mark.parametrize('change', [
    lambda value: value.update(frame_id='camera_color_optical_frame'),
    lambda value: value['stamp'].update(sec=97),
    lambda value: value['stamp'].update(sec=101),
    lambda value: value['stamp'].update(sec=True),
    lambda value: value['stamp'].update(nanosec=10**9),
    lambda value: value['objects']['tea_cup']['T_world_obj'][0].__setitem__(0, 2.),
    lambda value: value['objects']['tea_cup']['T_world_obj'][0].__setitem__(3, float('nan')),
    lambda value: value['objects']['tea_cup']['T_world_obj'][3].__setitem__(0, 1.),
])
def test_real_f2g_rejects_wrong_frame_stale_future_and_invalid_world_poses(node, change):
    data = payload()
    change(data)
    predict(node, data)
    assert not node.estimates
    node.pose_publishers['camera'].publish.assert_not_called()


def test_real_f2g_does_not_replace_a_newer_capture_with_an_out_of_order_result(node):
    newest = payload(99.5)
    predict(node, newest)
    older = payload(99.)
    older['objects']['tea_cup']['T_world_obj'][0][3] = 9.
    predict(node, older, now=10.1)
    result = output(node)
    assert result.header.stamp == Time(sec=99, nanosec=500000000)
    assert result.poses[NAMES.index('tea_cup')].position.x == .7


def test_real_empty_f2g_batch_clears_previous_object_without_rgbd_fallback(node):
    predict(node, payload())
    data = payload(99.5)
    data['objects'] = {}
    predict(node, data, now=10.1)
    assert all(np.isnan(vector(pose)).all() for pose in output(node).poses)
    assert output(node).header.stamp == Time(sec=99, nanosec=500000000)


def test_real_rgbd_uses_world_point_mean_not_smoothed_tracker_pose_and_has_nan_quaternion(node):
    points = np.tile([.1, -.2, .3], (50, 1))
    points[-1] = [1.1, -.7, .8]  # The mean intentionally differs from the median.
    observe(node, cloud(points, 99.25))
    result = output(node, 'rgbd_camera')
    assert result.header.frame_id == 'world'
    assert result.header.stamp == Time(sec=99, nanosec=250000000)
    values = vector(result.poses[NAMES.index('tea_cup')])
    np.testing.assert_allclose(values[:3], points.mean(axis=0), atol=1e-7)
    assert np.isnan(values[3:]).all()
    assert all(np.isnan(vector(pose)).all() for index, pose in enumerate(result.poses)
               if NAMES[index] != 'tea_cup')
    assert not node.estimates.get('camera')


@pytest.mark.parametrize('frame,stamp', [('camera_link', 99.), ('world', 97.), ('world', 101.)])
def test_real_rgbd_rejects_nonworld_stale_or_future_clouds(node, frame, stamp):
    observe(node, cloud(np.ones((50, 3)), stamp, frame))
    assert not node.real_points


def test_real_rgbd_ignores_nonfinite_points_before_computing_centroid(node):
    points = np.vstack([np.tile([.2, -.3, .4], (50, 1)),
                        [np.nan, 1., 2.], [1., np.inf, 2.]])
    observe(node, cloud(points))
    values = vector(output(node, 'rgbd_camera').poses[NAMES.index('tea_cup')])
    np.testing.assert_allclose(values[:3], [.2, -.3, .4], atol=1e-7)
    assert np.isnan(values[3:]).all()


def test_real_empty_cloud_clears_only_that_object(node):
    observe(node, cloud(np.tile([.2, -.3, .4], (50, 1))), 'tea_cup')
    observe(node, cloud(np.tile([.5, -.6, .7], (50, 1))), 'tea_infuser', now=10.1)
    observe(node, cloud([], 99.5), 'tea_cup', now=10.2)
    result = output(node, 'rgbd_camera')
    assert np.isnan(vector(result.poses[NAMES.index('tea_cup')])).all()
    np.testing.assert_allclose(vector(result.poses[NAMES.index('tea_infuser')])[:3],
                               [.5, -.6, .7], atol=1e-7)


def test_real_rgbd_rejects_out_of_order_cloud_for_only_the_same_object(node):
    observe(node, cloud(np.tile([.2, -.3, .4], (50, 1)), 99.5), 'tea_cup')
    observe(node, cloud(np.tile([9., 9., 9.], (50, 1)), 99.), 'tea_cup', now=10.1)
    observe(node, cloud(np.tile([.5, -.6, .7], (50, 1)), 99.25), 'tea_infuser', now=10.2)
    result = output(node, 'rgbd_camera')
    np.testing.assert_allclose(vector(result.poses[NAMES.index('tea_cup')])[:3],
                               [.2, -.3, .4], atol=1e-7)
    np.testing.assert_allclose(vector(result.poses[NAMES.index('tea_infuser')])[:3],
                               [.5, -.6, .7], atol=1e-7)


def test_real_rgbd_stale_object_expires_while_the_other_object_keeps_updating(node):
    observe(node, cloud(np.tile([.2, -.3, .4], (50, 1)), 99.5), 'tea_cup', now=10.)
    node.now = 101.1
    observe(node, cloud(np.tile([.5, -.6, .7], (50, 1)), 101.), 'tea_infuser', now=11.)
    node.now = 101.6
    with patch.object(LOCALISATION.time, 'monotonic', return_value=12.1):
        node._tick()
    result = output(node, 'rgbd_camera')
    assert np.isnan(vector(result.poses[NAMES.index('tea_cup')])).all()
    np.testing.assert_allclose(vector(result.poses[NAMES.index('tea_infuser')])[:3],
                               [.5, -.6, .7], atol=1e-7)
    node.now = 101.7
    observe(node, cloud(np.tile([.6, -.7, .8], (50, 1)), 101.5), 'tea_infuser', now=12.2)
    result = output(node, 'rgbd_camera')
    assert np.isnan(vector(result.poses[NAMES.index('tea_cup')])).all()
    np.testing.assert_allclose(vector(result.poses[NAMES.index('tea_infuser')])[:3],
                               [.6, -.7, .8], atol=1e-7)


def test_real_tick_republishes_all_six_streams_with_four_unavailable_and_names_metadata(node):
    predict(node, payload())
    observe(node, cloud(np.tile([.2, -.3, .4], (50, 1))))
    for now in (10.1, 10.2):
        with patch.object(LOCALISATION.time, 'monotonic', return_value=now):
            node._tick()
    for source in node.pose_publishers:
        assert node.pose_publishers[source].publish.call_count >= 2
        result = output(node, source)
        assert result.header.frame_id == 'world'
        assert len(result.poses) == len(NAMES)
    for source in ('clair', 'rgbd_clair', 'isaac_camera', 'isaac_clair'):
        assert all(np.isnan(vector(pose)).all() for pose in output(node, source).poses)
    assert np.isfinite(vector(output(node).poses[NAMES.index('tea_cup')])).all()
    assert np.isfinite(vector(output(node, 'rgbd_camera').poses[NAMES.index('tea_cup')])[:3]).all()
    assert json.loads(node.name_publisher.publish.call_args.args[0].data) == NAMES


def test_sim_truth_aliases_preserve_all_scene_objects_original_stamp_and_quaternions(node):
    node.mode = 'sim'
    truth = PoseArray(header=Header(frame_id='world', stamp=Time(sec=8, nanosec=125)))
    for index in range(len(NAMES)):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(index), -.2, .3
        pose.orientation.w = 1.
        truth.poses.append(pose)
    with patch.object(LOCALISATION.time, 'monotonic', return_value=10.):
        node._truth(truth)
    with patch.object(LOCALISATION.time, 'monotonic', return_value=10.1):
        node._publish_truth()
    for source in ('isaac_camera', 'isaac_clair'):
        result = output(node, source)
        assert result == truth
        assert all(np.isfinite(vector(pose)).all() for pose in result.poses)
    # Expiry cannot leave seemingly valid truth behind after simulator shutdown.
    with patch.object(LOCALISATION.time, 'monotonic', return_value=12.01):
        node._publish_truth()
    for source in ('isaac_camera', 'isaac_clair'):
        result = output(node, source)
        assert result.header == truth.header
        assert all(np.isnan(vector(pose)).all() for pose in result.poses)


def echo_line(node, label):
    return next(line for call in node.get_logger().info.call_args_list
                for line in call.args[0].splitlines()
                if line.startswith(f'tea_cup {label}:'))


def test_real_no_input_tick_still_publishes_six_nan_streams_for_late_subscribers(node):
    for now in (10., 10.1):
        with patch.object(LOCALISATION.time, 'monotonic', return_value=now):
            node._tick()
    assert not node.estimates
    for source, publisher in node.pose_publishers.items():
        assert publisher.publish.call_count == 2
        result = output(node, source)
        assert result.header.frame_id == 'world'
        assert len(result.poses) == len(NAMES)
        assert all(np.isnan(vector(pose)).all() for pose in result.poses)
    assert node.name_publisher.publish.call_count == 2


def test_real_capture_age_expiry_makes_both_published_pose_and_echo_nan_before_receive_age_expires(node):
    node.now = 100.9
    predict(node, payload(99.), now=10.)
    assert np.isfinite(vector(output(node).poses[NAMES.index('tea_cup')])).all()
    # An HTTP reply can arrive shortly before its original capture expires.
    node.now = 101.1
    with patch.object(LOCALISATION.time, 'monotonic', return_value=10.1):
        node._tick()
        node._echo(10.1)
    result = output(node)
    assert result.header.stamp == Time(sec=99)
    assert np.isnan(vector(result.poses[NAMES.index('tea_cup')])).all()
    line = echo_line(node, 'F2G(camera)')
    xyz = line.split('xyz [', 1)[1].split(']', 1)[0].split()
    quaternion = line.split('xyzw [', 1)[1].split(']', 1)[0].split()
    assert np.isnan(np.asarray(xyz + quaternion, dtype=float)).all()


def test_real_periodic_rgbd_publication_keeps_actual_receive_age_in_echo(node):
    observe(node, cloud(np.tile([.2, -.3, .4], (50, 1)), 99.5), now=10.)
    node.now = 100.2
    with patch.object(LOCALISATION.time, 'monotonic', return_value=10.5):
        node._tick()
        node._echo(10.5)
    assert np.isfinite(vector(output(node, 'rgbd_camera').poses[NAMES.index('tea_cup')])[:3]).all()
    assert 'age=0.5s' in echo_line(node, 'RGBD(camera)')
