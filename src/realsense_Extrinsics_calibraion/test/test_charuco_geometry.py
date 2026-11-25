"""Board anchoring preserves today's world and recovers a remounted camera."""
import cv2
import numpy as np
import pytest

from realsense_Extrinsics_calibraion.charuco_geometry import (
    MarkerGridGeometry, camera_from_board, inverse_transform, mean_transform,
    register_board, rigid_transform,
)


def transform(rotation=(.1, -.2, .05), translation=(.2, .1, .8)):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(rotation, dtype=float))[0]
    result[:3, 3] = translation
    return result


def test_fixed_board_preserves_approved_world_and_recovers_remount_with_optical_offset():
    world_optical = transform((2.1, .2, -.7), (.66, .15, .59))
    optical_board = transform((.4, -.1, .2), (.05, -.1, .85))
    world_board = register_board(world_optical, optical_board)
    np.testing.assert_allclose(camera_from_board(world_board, optical_board), world_optical, atol=1e-12)
    moved_optical = transform((2., .3, -.6), (.71, .16, .65))
    moved_observation = inverse_transform(moved_optical) @ world_board
    np.testing.assert_allclose(camera_from_board(world_board, moved_observation), moved_optical, atol=1e-12)
    link_optical = transform((-.9, .4, -.7), (.001, -.059, -.002))
    np.testing.assert_allclose(camera_from_board(world_board, moved_observation, link_optical),
                               moved_optical @ inverse_transform(link_optical), atol=1e-12)


def test_projected_marker_pose_rejects_corner_outliers_and_invalid_observations():
    board = MarkerGridGeometry.grid(6, 4, .075, .033)
    k = np.array([[900., 0, 640], [0, 900., 360], [0, 0, 1.]])
    d = np.array([-.04, .02, .001, -.001, 0.])
    truth = transform((.4, -.15, .05), (-.35, -.25, 1.4))
    points = cv2.projectPoints(board.object_corners, cv2.Rodrigues(truth[:3, :3])[0],
                              truth[:3, 3], k, d)[0].reshape(-1, 4, 2)
    ids = np.arange(len(points))
    result = board.estimate(points, ids, k, d)
    assert result is not None and result['rms_px'] < 1e-4
    np.testing.assert_allclose(result['transform'], truth, atol=1e-6)
    noisy = points.copy(); noisy[3, 1] += [60, -80]
    result = board.estimate(noisy, ids, k, d)
    assert result is not None and result['inlier_count'] == 4*len(points)-1
    np.testing.assert_allclose(result['transform'], truth, atol=1e-6)
    assert board.estimate(points[:3], ids[:3], k, d) is None
    assert board.estimate(np.full_like(points, np.nan), ids, k, d) is None
    assert board.estimate(points, np.zeros_like(ids), k, d) is None


def test_insufficient_spatial_coverage_and_high_reprojection_error_are_rejected():
    board = MarkerGridGeometry.grid(6, 6, .088, .026)
    k = np.array([[900., 0, 640], [0, 900., 360], [0, 0, 1.]])
    points = cv2.projectPoints(board.object_corners, np.array([.2, .1, .1]),
                              np.array([-.4, -.2, 1.5]), k, np.zeros(5))[0].reshape(-1, 4, 2)
    # A single row spans insufficient board height, despite having six markers.
    assert board.estimate(points[:6], np.arange(6), k, np.zeros(5)) is None
    noisy = points+np.random.default_rng(3).normal(0, 1.4, points.shape)
    assert board.estimate(noisy, np.arange(len(points)), k, np.zeros(5)) is None


def test_stationary_transform_averaging_rejects_outliers_and_motion():
    rng = np.random.default_rng(5)
    truth = transform()
    samples = [transform(np.array([.1, -.2, .05])+rng.normal(0, .0003, 3),
                         np.array([.2, .1, .8])+rng.normal(0, .0002, 3)) for _ in range(30)]
    samples += [transform((2., 0, 0), (2, 1, 1))]*3
    result = mean_transform(samples)
    assert result['inlier_count'] == 30
    np.testing.assert_allclose(result['transform'], truth, atol=.0002)
    with pytest.raises(ValueError):
        mean_transform(samples[:15]+[transform((.5, 0, 0), (.25, .1, .8))]*15)
    with pytest.raises(ValueError):
        mean_transform(samples[:2])
    bad = truth.copy(); bad[0, 0] = 2
    with pytest.raises(ValueError):
        rigid_transform(bad)


def test_identified_marker_grid_pose_survives_partial_views_and_reordered_ids():
    board = MarkerGridGeometry.grid(6, 5, .04, .012, 'DICT_5X5_100')
    k = np.array([[900., 0, 640], [0, 900., 360], [0, 0, 1.]])
    truth = transform((.4, -.1, .12), (-.15, -.1, .8))
    projected = cv2.projectPoints(board.object_corners, cv2.Rodrigues(truth[:3, :3])[0],
                                 truth[:3, 3], k, np.zeros(5))[0].reshape(-1, 4, 2)
    ids = np.array([25, 1, 4, 28, 15, 10])
    result = board.estimate(projected[ids], ids, k, np.zeros(5))
    assert result is not None and not result['ambiguous']
    assert set(result['marker_ids']) == set(ids)
    np.testing.assert_allclose(result['transform'], truth, atol=1e-6)
    assert board.estimate(projected[ids[:3]], ids[:3], k, np.zeros(5)) is None
    assert board.estimate(projected[ids], np.full(len(ids), 2), k, np.zeros(5)) is None
    # IDs from another board are not treated as new positional indices.
    assert board.estimate(projected[ids], ids+50, k, np.zeros(5)) is None


def test_marker_grid_real_detection_resolves_identity_and_wrong_dictionary_fails():
    board = MarkerGridGeometry.grid(5, 4, .04, .015, 'DICT_5X5_100')
    image = np.full((550, 700), 255, dtype=np.uint8)
    for key in range(20):
        marker = (cv2.aruco.generateImageMarker(board.dictionary, key, 70)
                  if hasattr(cv2.aruco, 'generateImageMarker') else
                  cv2.aruco.drawMarker(board.dictionary, key, 70))
        x, y = 100+(key % 5)*96, 70+(key // 5)*96
        image[y:y+70, x:x+70] = marker
    # Pixel pitch gives the exact geometric ratio needed by grid object points.
    board = MarkerGridGeometry.grid(5, 4, .04, .04*26/70, 'DICT_5X5_100')
    k = np.array([[900., 0, 350], [0, 900., 275], [0, 0, 1.]])
    result = board.detect(image, k, np.zeros(5))
    assert result is not None and len(result['marker_ids']) == 20
    assert result['rms_px'] < .2
    wrong = MarkerGridGeometry.grid(5, 4, .04, .04*26/70, 'DICT_6X6_100')
    assert wrong.detect(image, k, np.zeros(5)) is None
    with pytest.raises(ValueError):
        MarkerGridGeometry.grid(5, 4, .04, -.01)
    with pytest.raises(ValueError):
        MarkerGridGeometry.grid(5, 4, .04, .01, marker_ids=[0]*20)


def test_aprilgrid_two_bit_black_border_is_configured_for_detection():
    board = MarkerGridGeometry.grid(5, 4, .088, .026, 'DICT_APRILTAG_36h11', marker_border_bits=2)
    image = np.full((650, 850), 255, dtype=np.uint8)
    for key in range(20):
        marker = (cv2.aruco.generateImageMarker(board.dictionary, key, 88, borderBits=2)
                  if hasattr(cv2.aruco, 'generateImageMarker') else
                  cv2.aruco.drawMarker(board.dictionary, key, 88, borderBits=2))
        x, y = 100+(key % 5)*114, 80+(key // 5)*114
        image[y:y+88, x:x+88] = marker
    k = np.array([[900., 0, 425], [0, 900., 325], [0, 0, 1.]])
    result = board.detect(image, k, np.zeros(5))
    assert result is not None and len(result['marker_ids']) == 20
    assert result['rms_px'] < .3
    wrong_border = MarkerGridGeometry.grid(5, 4, .088, .026, 'DICT_APRILTAG_36h11', marker_border_bits=1)
    assert wrong_border.detect(image, k, np.zeros(5)) is None


def test_good_planar_fit_does_not_depend_on_minimal_ransac_hypotheses(monkeypatch):
    board = MarkerGridGeometry.grid(6, 6, .088, .026, 'DICT_APRILTAG_36h11', marker_border_bits=2)
    k = np.array([[643., 0., 642.], [0., 642., 364.], [0., 0., 1.]])
    truth = transform((2.1, .05, .02), (-.3, .15, .8))
    points = cv2.projectPoints(board.object_corners, cv2.Rodrigues(truth[:3, :3])[0],
                              truth[:3, 3], k, np.zeros(5))[0].reshape(-1, 4, 2)
    points += np.random.default_rng(9).normal(0, .16, points.shape)
    def bad_ransac(*_args, **_kwargs):
        raise AssertionError('A good all-corner planar solution must bypass RANSAC')
    monkeypatch.setattr(cv2, 'solvePnPRansac', bad_ransac)
    result = board.estimate(points, np.arange(36), k, np.zeros(5))
    assert result is not None and result['inlier_count'] == 144
    assert result['rms_px'] < .3
