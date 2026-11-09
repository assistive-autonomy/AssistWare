"""Offline geometry test: synthetic tilted camera with a flat table + clutter."""
import math
import numpy as np
import pytest

from realsense_world_viz.plane import (
    fit_plane, matrix_to_quaternion, quaternion_to_matrix, rotation_from_table_normal,
    registered_camera_position,
)


def test_table_leveling():
    rng = np.random.default_rng(44)
    pitch = math.radians(53)
    roll = math.radians(-9)
    ry = np.array([[math.cos(pitch), 0, math.sin(pitch)],
                   [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    rx = np.array([[1, 0, 0],
                   [0, math.cos(roll), -math.sin(roll)],
                   [0, math.sin(roll), math.cos(roll)]])
    r_true = ry @ rx
    height = 0.75
    world_points = np.column_stack((
        rng.uniform(0.3, 1.6, 5000),
        rng.uniform(-0.65, 0.65, 5000),
        np.zeros(5000),
    ))
    camera_points = (world_points - [0, 0, height]) @ r_true
    camera_points += rng.normal(0, 0.003, camera_points.shape)
    # Add non-table objects / outliers.
    clutter = rng.uniform([-0.2, -0.5, -0.2], [2.0, 0.5, 0.9], (600, 3))
    candidates = np.vstack((camera_points, clutter))
    normal, offset, inlier_mask = fit_plane(candidates)
    if offset > 0:
        normal, offset = -normal, -offset
    r_fit = rotation_from_table_normal(normal)
    assert abs(offset + height) < 0.02, (offset, height)
    assert inlier_mask.sum() > 4600
    assert np.allclose(r_fit @ normal, [0, 0, 1], atol=0.015)
    points_world_est = camera_points @ r_fit.T + [0, 0, -offset]
    assert np.median(np.abs(points_world_est[:, 2])) < 0.01
    q = matrix_to_quaternion(r_fit)
    assert np.allclose(quaternion_to_matrix(*q), r_fit, atol=1e-7)


def test_surveyed_registration_keeps_table_height():
    # A point directly under the tilted camera must land on the surveyed table.
    normal = np.array([-0.6, 0.0, 0.8])
    rotation = rotation_from_table_normal(normal, yaw_deg=-90)
    camera = registered_camera_position(.59, camera_x=.664, camera_y=.182,
                                        table_z=-.001772845)
    assert np.allclose(camera, [.664, .182, .588227155])
    assert np.allclose(rotation @ (-.59 * normal) + camera,
                       [.664, .182, -.001772845])


def test_default_and_measured_height_registration():
    assert np.array_equal(registered_camera_position(.59), [0, 0, .59])
    assert np.allclose(registered_camera_position(.59, table_z=-.002, camera_height=.61),
                       [0, 0, .608])


@pytest.mark.parametrize('changes', [
    {'fitted_height': 0}, {'camera_height': -.01}, {'camera_height': float('nan')},
    {'camera_x': float('inf')}, {'camera_y': float('nan')}, {'table_z': float('-inf')},
])
def test_invalid_registration_is_rejected(changes):
    values = {'fitted_height': .59, **changes}
    with pytest.raises(ValueError):
        registered_camera_position(**values)
