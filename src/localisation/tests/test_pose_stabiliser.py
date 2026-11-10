"""Rest locks are exact, observable motion releases them, and priors stay local."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


SPEC = importlib.util.spec_from_file_location('pose_stabiliser', Path(__file__).parents[1]/'scripts/pose_stabiliser.py')
FILTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FILTER)


def pose(x=.8, y=-.3, z=.05, degrees=0.):
    return np.r_[[x, y, z], Rotation.from_euler('z', degrees, degrees=True).as_quat()]


def observe(tracker, stamp, value=None, rgbd=None, source='camera'):
    observations = {source: (stamp, pose() if value is None else value)}
    if rgbd is not None:
        observations['rgbd_camera'] = (stamp, np.r_[rgbd, [np.nan]*4])
    return tracker.update(observations, stamp+.05)


def lock(tracker, value=None, rgbd=None):
    output = None
    for i in range(tracker.window):
        output = observe(tracker, 10+i*.2, value, rgbd)
    assert tracker.stationary
    return output


def test_new_pose_available_immediately_but_duplicate_ticks_do_not_create_observations():
    tracker = FILTER.PoseStabiliser('tea_cup')
    first = observe(tracker, 10.)
    for tick in np.arange(10.1, 10.8, .1):
        np.testing.assert_array_equal(tracker.update({'camera': (10., pose())}, tick), first)
    assert len(tracker.samples) == 1 and not tracker.stationary and tracker.stamp == 10.


def test_stationary_position_and_rotation_are_exactly_constant_despite_new_jitter():
    tracker = FILTER.PoseStabiliser('tea_cup')
    rng = np.random.default_rng(4)
    for i in range(8):
        value = pose(degrees=rng.normal(0., .8))
        value[:3] += rng.normal(0., .0008, 3)
        result = observe(tracker, 10+i*.2, value)
    assert tracker.stationary
    held = result.copy()
    for i in range(25):
        value = pose(degrees=rng.normal(0., 1.))
        value[:3] += rng.normal(0., .001, 3)
        np.testing.assert_array_equal(observe(tracker, 12+i*.2, value), held)


def test_slow_cumulative_motion_releases_lock_even_when_each_step_is_small():
    tracker = FILTER.PoseStabiliser('tea_cup')
    held = lock(tracker)
    for i in range(1, 14):
        result = observe(tracker, 11.4+i*.2, pose(x=.8+i*.002))
    assert not tracker.stationary
    assert result[0] > held[0]+.015


def test_one_translation_or_quaternion_outlier_does_not_release_a_rest_lock():
    tracker = FILTER.PoseStabiliser('tea_cup')
    held = lock(tracker)
    np.testing.assert_array_equal(observe(tracker, 12., pose(x=1.5, degrees=150)), held)
    np.testing.assert_array_equal(observe(tracker, 12.2), held)
    assert tracker.stationary


def test_rgbd_motion_confirmation_rejects_f2g_position_drift_without_averaging_origins():
    tracker = FILTER.PoseStabiliser('tea_cup')
    rgbd = np.array([.79, -.31, .06])
    held = lock(tracker, rgbd=rgbd)
    np.testing.assert_allclose(held[:3], [.8, -.3, .05])
    for i in range(5):
        np.testing.assert_array_equal(observe(tracker, 12+i*.2, pose(x=.83), rgbd), held)
    assert tracker.stationary
    for i in range(4):
        result = observe(tracker, 13+i*.2, pose(x=.83), rgbd+[.03, 0, 0])
    assert not tracker.stationary and result[0] > .81


def test_quaternion_sign_flips_are_not_physical_motion():
    tracker = FILTER.PoseStabiliser('tea_cup')
    for i in range(15):
        value = pose(degrees=38.)
        value[3:] *= (-1)**i
        result = observe(tracker, 10+i*.2, value)
    assert tracker.stationary
    assert FILTER.angle(result[3:], pose(degrees=38.)[3:]) < 1e-10


def test_coherent_cup_rotation_in_place_releases_lock():
    tracker = FILTER.PoseStabiliser('tea_cup')
    held = lock(tracker)
    for i in range(6):
        result = observe(tracker, 12+i*.2, pose(degrees=25.))
    assert not tracker.stationary
    assert FILTER.angle(held[3:], result[3:]) > np.deg2rad(15.)


def test_infuser_low_rgbd_height_applies_upright_prior_without_changing_box_centre():
    tracker = FILTER.PoseStabiliser('tea_infuser')
    value = pose(x=1.04, y=-.22, z=.081)
    value[3:] = Rotation.from_euler('xyz', [70, 4, 20], degrees=True).as_quat()
    for i in range(10):
        result = observe(tracker, 10+i*.2, value, [1.03, -.21, .015])
    assert tracker.on_table and tracker.stationary
    np.testing.assert_allclose(Rotation.from_quat(result[3:]).as_matrix()[:, 1], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(result[:3], value[:3], atol=1e-12)
    held = result.copy()
    for i, degrees in enumerate([4., -10., 18., -15., 5., -5.]):
        noisy = value.copy()
        noisy[3:] = (Rotation.from_euler('z', degrees, degrees=True)*Rotation.from_quat(value[3:])).as_quat()
        np.testing.assert_array_equal(observe(tracker, 12+i*.2, noisy, [1.03, -.21, .015]), held)


def test_infuser_contact_prior_does_not_activate_from_one_low_sample_or_when_lifted():
    tracker = FILTER.PoseStabiliser('tea_infuser')
    result = observe(tracker, 10., rgbd=[1., -.2, .015])
    assert not tracker.on_table
    assert FILTER.angle(result[3:], pose()[3:]) < 1e-12
    for i in range(10):
        observe(tracker, 10.2+i*.2, rgbd=[1., -.2, .09])
    assert not tracker.on_table


def test_new_rgbd_contact_applies_prior_even_between_f2g_captures():
    tracker = FILTER.PoseStabiliser('tea_infuser')
    result = observe(tracker, 10., rgbd=[1., -.2, .015])
    assert not tracker.on_table
    for stamp in (10.1, 10.2):
        result = tracker.update({'camera': (10., pose()),
            'rgbd_camera': (stamp, np.r_[[1., -.2, .015], [np.nan]*4])}, stamp+.05)
    assert tracker.on_table and tracker.stamp == 10. and len(tracker.samples) == 1
    np.testing.assert_allclose(Rotation.from_quat(result[3:]).as_matrix()[:, 1], [0, 0, 1], atol=1e-12)


def test_small_coherent_lift_releases_contact_before_absolute_height_threshold():
    tracker = FILTER.PoseStabiliser('tea_infuser')
    value = pose(z=.081)
    value[3:] = Rotation.from_euler('x', 90, degrees=True).as_quat()
    lock(tracker, value, [1., -.2, .015])
    for i in range(4):
        observe(tracker, 12+i*.2, pose(z=.096), [1., -.2, .030])
    assert not tracker.on_table
    # A lifted but stationary object must not re-enter from the broad start band.
    for i in range(8):
        observe(tracker, 13+i*.2, pose(z=.096), [1., -.2, .030])
    assert not tracker.on_table


def test_missing_or_stale_orientation_never_creates_a_finite_6d_pose():
    tracker = FILTER.PoseStabiliser('tea_cup')
    assert tracker.update({'rgbd_camera': (10., np.r_[[.8, -.3, .05], [np.nan]*4])}, 10.1) is None
    held = lock(tracker)
    assert tracker.update({'camera': (11.4, held)}, 12.5) is None
    assert not tracker.stationary
    result = observe(tracker, 13., pose(x=.9))
    np.testing.assert_allclose(result[:3], [.9, -.3, .05])


def test_cross_camera_consensus_rejects_large_disagreement_and_uses_small_consensus():
    tracker = FILTER.PoseStabiliser('tea_cup')
    result = tracker.update({'camera': (10., pose()), 'clair': (10., pose(x=4., degrees=170.))}, 10.05)
    np.testing.assert_allclose(result[:3], pose()[:3])
    tracker.update({'camera': (10., pose()), 'clair': (10.5, pose(x=4., degrees=170.))}, 10.55)
    assert tracker.stamp == 10. and len(tracker.samples) == 1
    tracker = FILTER.PoseStabiliser('tea_cup')
    result = tracker.update({'camera': (10., pose()), 'clair': (10., pose(x=.804))}, 10.05)
    np.testing.assert_allclose(result[:3], [.802, -.3, .05])


def test_sim_truth_uses_its_own_frame_family_without_blending_f2g_pivots():
    tracker = FILTER.PoseStabiliser('tea_cup')
    result = tracker.update({'camera': (10., pose()), 'isaac_camera': (10., pose(x=.5)),
                             'isaac_clair': (10., pose(x=.5))}, 10.05)
    np.testing.assert_allclose(result[:3], [.5, -.3, .05])
    result = tracker.update({'camera': (10.2, pose())}, 10.25)
    np.testing.assert_allclose(result[:3], [.8, -.3, .05])


def test_public_reset_clears_all_frame_dependent_history_and_current_pose():
    tracker = FILTER.PoseStabiliser('tea_infuser')
    lock(tracker, rgbd=[1., -.2, .015])
    assert tracker.pose is not None and tracker.on_table
    tracker.reset()
    assert tracker.pose is None and tracker.stamp == 0.
    assert not tracker.samples and not tracker.source_history and not tracker.source_seen
    assert not tracker.contact_height and not tracker.on_table and not tracker.stationary


def test_one_invalid_f2g_batch_coasts_the_exact_lock_without_refreshing_capture_stamp():
    tracker = FILTER.PoseStabiliser('tea_cup', max_age=2.)
    rgbd = np.array([.79, -.31, .06])
    held = lock(tracker, rgbd=rgbd)
    capture_stamp = tracker.stamp
    invalid = {'camera': (11.6, np.full(7, np.nan)),
               'rgbd_camera': (11.6, np.r_[rgbd, [np.nan]*4])}
    np.testing.assert_array_equal(tracker.update(invalid, 11.65), held)
    assert tracker.stationary and tracker.stamp == capture_stamp
    np.testing.assert_array_equal(observe(tracker, 11.8, rgbd=rgbd), held)
    assert tracker.stationary


def test_missing_rgbd_packet_uses_fresh_valid_history_without_dropping_table_prior():
    tracker = FILTER.PoseStabiliser('tea_infuser', max_age=2.)
    held = lock(tracker, rgbd=[1., -.2, .015])
    result = tracker.update({'camera': (11.6, pose()),
                            'rgbd_camera': (11.6, np.full(7, np.nan))}, 11.65)
    assert tracker.stationary and tracker.on_table
    np.testing.assert_array_equal(result, held)


def test_stationary_infuser_ignores_many_coherent_yaw_spikes_when_rgbd_is_still():
    tracker = FILTER.PoseStabiliser('tea_infuser', max_age=2.)
    rgbd = [1., -.2, .015]
    held = lock(tracker, rgbd=rgbd)
    for i in range(8):
        result = observe(tracker, 12+i*.2, pose(degrees=110.), rgbd)
        np.testing.assert_array_equal(result, held)
    assert tracker.stationary and tracker.on_table


def test_coasting_ends_when_original_orientation_capture_exceeds_two_seconds():
    tracker = FILTER.PoseStabiliser('tea_cup', max_age=2.)
    rgbd = np.array([.79, -.31, .06])
    held = lock(tracker, rgbd=rgbd)
    original = tracker.stamp
    for stamp in (11.8, 12.8, 13.35):
        result = tracker.update({'rgbd_camera': (stamp, np.r_[rgbd, [np.nan]*4])}, stamp+.01)
        np.testing.assert_array_equal(result, held)
        assert tracker.stamp == original
    assert tracker.update({'rgbd_camera': (13.5, np.r_[rgbd, [np.nan]*4])}, 13.51) is None
    assert not tracker.stationary and tracker.pose is None


def test_rgbd_motion_during_invalid_f2g_batch_invalidates_the_old_lock():
    tracker = FILTER.PoseStabiliser('tea_cup', max_age=2.)
    rgbd = np.array([.79, -.31, .06])
    lock(tracker, rgbd=rgbd)
    result = tracker.update({'camera': (11.6, np.full(7, np.nan)),
        'rgbd_camera': (11.6, np.r_[rgbd+[.03, 0, 0], [np.nan]*4])}, 11.65)
    assert result is None and tracker.pose is None and not tracker.stationary


def test_rgbd_only_startup_does_not_coast_or_invent_an_orientation():
    tracker = FILTER.PoseStabiliser('tea_infuser', max_age=2.)
    for stamp in (10., 10.2, 10.4):
        assert tracker.update({'rgbd_camera': (stamp, np.r_[[1., -.2, .015], [np.nan]*4])}, stamp+.01) is None
    assert tracker.pose is None and not tracker.stationary


@pytest.mark.parametrize('kwargs', [{'window': 2}, {'window': 121}, {'max_age': 0}, {'position_radius': .03}, {'table_z': np.nan}])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FILTER.PoseStabiliser('tea_cup', **kwargs)
