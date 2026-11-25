"""Calibration transitions clear centres and reject results from older camera poses."""
import numpy as np
from std_msgs.msg import String

from test_pipeline import inputs, tracker_env


def test_calibration_during_mask_processing_drops_result_and_resets_centres(tracker_env, monkeypatch):
    env, node = tracker_env, tracker_env.node
    node.process(*inputs(10.))
    original = {name: track.centre.copy() for name, track in node.tracks.items()}
    masks_process = env.masks.process

    def changed_calibration(rgb, boxes):
        env.now[0] = 10.2
        node.calibration(String(data='calibrating'))
        env.now[0] = 10.25
        node.calibration(String(data='ready'))
        env.tf.transform.translation.x = 2.
        node.buffer.set_transform_static(env.tf, 'test')
        return masks_process(rgb, boxes)

    monkeypatch.setattr(env.masks, 'process', changed_calibration)
    node.process(*inputs(10.1))
    assert node.calibration_generation == 1
    for name, track in node.tracks.items():
        assert track.centre is None and track.stamp is None
        assert node.last_success[name] is None
        assert len(node.publishers_by_object[name]['pose'].messages) == 1
    monkeypatch.setattr(env.masks, 'process', masks_process)
    env.now[0] = 10.4
    node.process(*inputs(10.3))
    for name, track in node.tracks.items():
        np.testing.assert_allclose(track.centre, original[name] + [1., 0., 0.], atol=1e-6)
        assert len(node.publishers_by_object[name]['pose'].messages) == 2


def test_calibrating_or_pre_ready_frames_never_queue_or_process_masks(tracker_env, monkeypatch):
    env, node = tracker_env, tracker_env.node

    def forbidden(*_):
        raise AssertionError('A frame from an outdated calibration reached mask processing')

    monkeypatch.setattr(env.masks, 'process', forbidden)
    node.receive(*inputs(10.))
    assert node.pending is not None
    node.calibration(String(data='calibrating'))
    assert node.pending is None
    node.receive(*inputs(10.1))
    node.process(*inputs(10.1))
    assert node.pending is None
    node.calibration(String(data='calibrating'))
    assert node.calibration_generation == 1
    env.now[0] = 10.3
    node.calibration(String(data='ready'))
    node.receive(*inputs(10.2))
    node.process(*inputs(10.2))
    assert node.pending is None
    assert all(not pubs['pose'].messages for pubs in node.publishers_by_object.values())
    node.receive(*inputs(10.3))
    assert node.pending is not None
