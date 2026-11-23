"""Check Cartesian command bounds independently of ROS and Isaac."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


SPEC = importlib.util.spec_from_file_location(
    "follow_target", Path(__file__).parents[1] / "scripts/follow_target.py")
FOLLOW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FOLLOW)


class BoundedPositionTests(unittest.TestCase):
    def test_nearby_target_is_preserved(self):
        current = np.array([.3, -.2, .6])
        desired = current + [.01, -.02, .03]
        np.testing.assert_allclose(FOLLOW.bounded_position(current, desired), desired)

    def test_far_diagonal_step_keeps_direction_and_controller_margin(self):
        current = np.array([.3, -.2, .6])
        desired = current + [.3, -.4, .5]
        command = FOLLOW.bounded_position(current, desired)
        step = command-current
        self.assertAlmostEqual(float(np.linalg.norm(step)), .12)
        self.assertLess(float(np.linalg.norm(step)), .15)
        np.testing.assert_allclose(step / np.linalg.norm(step),
                                   (desired-current) / np.linalg.norm(desired-current))

    def test_zero_distance_returns_independent_finite_position(self):
        current = np.array([.3, -.2, .6])
        command = FOLLOW.bounded_position(current, current)
        np.testing.assert_array_equal(command, current)
        self.assertTrue(np.isfinite(command).all())
        command[0] = 0.
        self.assertEqual(current[0], .3)

    def test_custom_bound_and_exact_boundary_do_not_overshoot(self):
        for desired in ([.05, 0., 0.], [.5, 0., 0.]):
            with self.subTest(desired=desired):
                np.testing.assert_allclose(
                    FOLLOW.bounded_position([0., 0., 0.], desired, .05), [.05, 0., 0.])

    def test_repeated_bounded_commands_converge_to_distant_target(self):
        current = np.array([.3, -.2, .6])
        desired = current + [.4, -.2, .3]
        for _ in range(6):
            previous = current
            current = FOLLOW.bounded_position(current, desired)
            self.assertLessEqual(float(np.linalg.norm(current-previous)), .12+1e-12)
            self.assertLessEqual(float(np.linalg.norm(desired-current)),
                                 float(np.linalg.norm(desired-previous))+1e-12)
        np.testing.assert_allclose(current, desired)

    def test_invalid_positions_are_rejected(self):
        bad_positions = ([0., 0.], [[0., 0., 0.]], [0., np.nan, 0.], [np.inf, 0., 0.])
        for bad in bad_positions:
            with self.subTest(position=bad):
                with self.assertRaises(ValueError):
                    FOLLOW.bounded_position(bad, [0., 0., 0.])
                with self.assertRaises(ValueError):
                    FOLLOW.bounded_position([0., 0., 0.], bad)


if __name__ == "__main__":
    unittest.main()
