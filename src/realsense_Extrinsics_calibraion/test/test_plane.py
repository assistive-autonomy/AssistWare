"""Camera TF rotations retain orientation across ROS quaternion conversion."""
import numpy as np
import pytest

from realsense_Extrinsics_calibraion.plane import matrix_to_quaternion, quaternion_to_matrix


@pytest.mark.parametrize('rotation', [
    np.eye(3),
    np.diag([1., -1., -1.]),
    np.diag([-1., 1., -1.]),
    np.diag([-1., -1., 1.]),
    np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]),
    np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]),
])
def test_rotation_roundtrip_including_half_turns(rotation):
    quaternion = matrix_to_quaternion(rotation)
    np.testing.assert_allclose(np.linalg.norm(quaternion), 1., atol=1e-12)
    np.testing.assert_allclose(quaternion_to_matrix(*quaternion), rotation, atol=1e-12)
    np.testing.assert_allclose(quaternion_to_matrix(*(-3. * quaternion)), rotation, atol=1e-12)
