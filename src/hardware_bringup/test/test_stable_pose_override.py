"""Display takeover is bounded, reversible and cannot change raw estimates."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from geometry_msgs.msg import PoseStamped
import numpy as np


SPEC = importlib.util.spec_from_file_location(
    'stable_pose_override', Path(__file__).parents[1]/'scripts/stable_pose_override.py')
OVERRIDE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OVERRIDE)


class Node:
    now = 100.
    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(self.now*1e9)))
    def create_subscription(self, *_):
        return object()
    def destroy_subscription(self, _):
        pass


def pose(stamp=99.9):
    message = PoseStamped()
    message.header.frame_id = 'world'
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(round(stamp*1e9), 10**9)
    message.pose.position.x, message.pose.position.y, message.pose.position.z = .7, -.3, .05
    message.pose.orientation.z = message.pose.orientation.w = 2**-.5
    return message


def test_takeover_freezes_robust_size_and_timeout_returns_exact_raw_box(monkeypatch):
    now = [5.]
    monkeypatch.setattr(OVERRIDE.time, 'monotonic', lambda: now[0])
    node = Node()
    override = OVERRIDE.StablePoseOverrides(node)
    raw = np.eye(4)
    for index, size in enumerate([.08, .081, .8, .079, .08]):
        override.select('tea_cup', raw, [size, .09, .1], node.now, 99.+index*.1)
    override.receive(pose(), 'tea_cup')
    matrix, size, stable = override.select('tea_cup', raw, [.081, .09, .1], node.now, 99.6)
    assert stable
    np.testing.assert_allclose(matrix[:3, 3], [.7, -.3, .05])
    np.testing.assert_allclose(matrix[:3, :3], [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], atol=1e-12)
    frozen = size.copy()
    _, size, stable = override.select('tea_cup', raw, [.3, .4, .5], node.now, 99.7)
    assert stable
    np.testing.assert_array_equal(size, frozen)
    now[0] += .601
    matrix, size, stable = override.select('tea_cup', raw, [.3, .4, .5], node.now, 99.7)
    assert not stable and matrix is raw
    np.testing.assert_array_equal(size, [.3, .4, .5])
    np.testing.assert_array_equal(raw, np.eye(4))


def test_bad_quaternion_nan_or_wrong_frame_clear_takeover_and_future_does_not_poison_it(monkeypatch):
    monkeypatch.setattr(OVERRIDE.time, 'monotonic', lambda: 5.)
    override = OVERRIDE.StablePoseOverrides(Node())
    for invalid in ('nan', 'quaternion', 'frame'):
        override.receive(pose(), 'tea_infuser')
        message = pose()
        if invalid == 'nan':
            message.pose.position.z = float('nan')
        elif invalid == 'quaternion':
            message.pose.orientation.w = 4.
        else:
            message.header.frame_id = 'camera'
        override.receive(message, 'tea_infuser')
        assert not override.select('tea_infuser', np.eye(4), [.04, .166, .04], 100., 99.9)[2]
    override.receive(pose(101.), 'tea_infuser')
    override.receive(pose(99.95), 'tea_infuser')
    assert override.select('tea_infuser', np.eye(4), [.04, .166, .04], 100., 99.9)[2]


def test_old_messages_cannot_replace_newer_pose_and_acquisition_age_expires_even_with_receipt(monkeypatch):
    monkeypatch.setattr(OVERRIDE.time, 'monotonic', lambda: 5.)
    override = OVERRIDE.StablePoseOverrides(Node())
    override.receive(pose(99.95), 'tea_cup')
    old = pose(99.8)
    old.pose.position.x = 99.
    override.receive(old, 'tea_cup')
    matrix, _, stable = override.select('tea_cup', np.eye(4), [.08, .09, .1], 100., 99.9)
    assert stable and matrix[0, 3] == .7
    assert not override.select('tea_cup', np.eye(4), [.08, .09, .1], 102.5, 99.9)[2]
    override.clear()
    assert not override.poses and not override.stamps


def test_brief_prediction_gap_keeps_pose_and_dimensions_but_process_stop_still_reverts(monkeypatch):
    mono = [5.]
    monkeypatch.setattr(OVERRIDE.time, 'monotonic', lambda: mono[0])
    node = Node()
    override = OVERRIDE.StablePoseOverrides(node)
    raw = np.eye(4)
    override.receive(pose(99.9), 'tea_infuser')
    matrix, size, active = override.select('tea_infuser', raw, [.04, .166, .04], node.now, 99.9)
    assert active
    original_matrix, original_size = matrix.copy(), size.copy()
    # The stabiliser keeps publishing the same held pose during a 1.3 s F2G gap.
    for elapsed in (.5, 1., 1.3):
        node.now, mono[0] = 100.+elapsed, 5.+elapsed
        override.receive(pose(99.9), 'tea_infuser')
        matrix, size, active = override.select('tea_infuser', raw, [.08, .25, .08], node.now, 100.)
        assert active
        np.testing.assert_array_equal(matrix, original_matrix)
        np.testing.assert_array_equal(size, original_size)
    mono[0] += .601  # Stopping localisation is still detected through receive age.
    assert not override.select('tea_infuser', raw, [.08, .25, .08], node.now, 100.)[2]


def test_missing_raw_box_requires_fresh_stable_pose_and_bounded_geometry_cache(monkeypatch):
    mono = [5.]
    monkeypatch.setattr(OVERRIDE.time, 'monotonic', lambda: mono[0])
    node = Node()
    override = OVERRIDE.StablePoseOverrides(node)
    override.select('tea_cup', np.eye(4), [.08, .09, .1], 100., 99.9)
    assert override.select_missing('tea_cup', 100.) is None
    override.receive(pose(), 'tea_cup')
    assert override.select_missing('tea_cup', 100.)[2]
    mono[0] += .601
    assert override.select_missing('tea_cup', 100.) is None
    override.receive(pose(), 'tea_cup')
    invalid = pose(); invalid.pose.position.x = float('nan')
    override.receive(invalid, 'tea_cup')
    assert override.select_missing('tea_cup', 100.) is None
    node.now = 102.
    override.receive(pose(102.), 'tea_cup')
    assert override.select_missing('tea_cup', 102.) is None  # Raw geometry is over two seconds old.


def test_configured_objects_get_independent_pose_topics_and_size_histories():
    topics = []
    node = Node()
    node.create_subscription = lambda kind, topic, callback, depth: topics.append(topic) or object()
    names = tuple(f'object_{index}' for index in range(10))
    override = OVERRIDE.StablePoseOverrides(node, objects=names)
    assert topics == ['/'+name+'_pose' for name in names]
    assert set(override.sizes) == set(names)
    for index, name in enumerate(names):
        message = pose()
        message.pose.position.x = float(index)
        override.receive(message, name)
        matrix, size, stable = override.select(name, np.eye(4), [.1, .2, .3], 100., 99.9)
        assert stable and matrix[0, 3] == index
        np.testing.assert_array_equal(size, [.1, .2, .3])
    override.receive(pose(), 'unconfigured')
    assert 'unconfigured' not in override.poses
