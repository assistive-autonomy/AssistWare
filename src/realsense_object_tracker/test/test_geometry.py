import numpy as np
from realsense_object_tracker.geometry import masked_points, transform_points, CentreTrack


def test_depth_outliers_and_backprojection():
    depth = np.ones((100, 100), np.float32)
    depth[:10] = 2.5
    depth[20:25] = np.nan
    k = [100., 0., 50., 0., 100., 50., 0., 0., 1.]
    points = masked_points(depth, np.ones_like(depth, bool), k, stride=1)
    assert np.allclose(points[:, 2], 1.)
    assert np.allclose(np.median(points, axis=0), [-.005, .07, 1.], atol=.015)
    assert masked_points(depth, np.zeros_like(depth, bool), k) is None


def test_world_transform():
    points = np.array([[1., 0., 0.]])
    q = [0., 0., np.sqrt(.5), np.sqrt(.5)]
    assert np.allclose(transform_points(points, [1., 2., 3.], q), [[1., 3., 3.]])


def test_smoothing_gate_and_reacquisition():
    track = CentreTrack(.1, .6, .2)
    assert np.allclose(track.update(np.zeros(3), 1.), 0.)
    assert 0 < track.update(np.array([.1, 0, 0]), 1.1)[0] < .1
    assert track.update(np.ones(3), 1.2) is None
    assert np.allclose(track.update(np.ones(3), 2.), 1.)
