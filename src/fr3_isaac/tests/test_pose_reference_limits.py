"""Moving targets must remain smooth without sacrificing ordinary tracking."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "fr3_reference_limits", Path(__file__).resolve().parents[1]/"scripts/fr3_node.py")
fr3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fr3)


class PoseReferenceLimitsTests(unittest.TestCase):
    quaternion = [0., 0., 0., 1.]
    dt = .001
    speed_limit = .35
    acceleration_limit = .8

    def reference(self):
        return fr3.PoseReference(
            [0., 0., 0.], self.quaternion, filter_rate=35.,
            max_linear_speed=self.speed_limit, max_angular_speed=.5,
            max_linear_acceleration=self.acceleration_limit)

    def bounded_step(self, reference, target):
        previous_velocity = reference.linear_velocity.copy()
        position, quaternion = reference.update(target, self.quaternion, self.dt)
        self.assertTrue(np.isfinite(position).all())
        self.assertLessEqual(np.linalg.norm(reference.linear_velocity),
                             self.speed_limit+1e-12)
        self.assertLessEqual(np.linalg.norm(reference.linear_velocity-previous_velocity),
                             self.acceleration_limit*self.dt+1e-12)
        np.testing.assert_allclose(quaternion, self.quaternion, atol=1e-12)
        return position

    def test_diagonal_jumps_bound_total_speed_and_acceleration(self):
        """Limits apply to spatial magnitude, including abrupt direction changes."""
        reference = self.reference()
        targets = ([1., 1., 1.], [-1., 1., -.5], [1., -1., 1.])
        speeds = []
        for target in targets:
            for _ in range(1000):
                self.bounded_step(reference, target)
                speeds.append(np.linalg.norm(reference.linear_velocity))
        # A solution that refuses to move would satisfy bounds but fail the task.
        self.assertGreater(max(speeds), .30)

    def test_starting_from_rest_does_not_instantly_jump_to_full_speed(self):
        reference = self.reference()
        position = self.bounded_step(reference, [0., 0., 1.])
        self.assertGreater(position[2], 0.)
        self.assertLessEqual(np.linalg.norm(position),
                             .5*self.acceleration_limit*self.dt**2+1e-12)
        self.assertLess(np.linalg.norm(reference.linear_velocity), .01)

    def test_reversing_target_brakes_before_reversing_velocity(self):
        reference = self.reference()
        for _ in range(1000):
            self.bounded_step(reference, [1., 0., 0.])
        forward_velocity = reference.linear_velocity[0]
        self.assertGreater(forward_velocity, .30)
        self.bounded_step(reference, [-1., 0., 0.])
        self.assertGreater(reference.linear_velocity[0], 0.)
        self.assertLess(reference.linear_velocity[0], forward_velocity)
        for _ in range(1000):
            self.bounded_step(reference, [-1., 0., 0.])
        self.assertLess(reference.linear_velocity[0], -.30)

    def test_slow_and_moderate_frame_sampled_motion_tracks_closely(self):
        """A held 50 Hz target must not create a repeated stop/start reference."""
        for speed in (.03, .15):
            with self.subTest(target_speed=speed):
                reference = self.reference()
                errors, speeds = [], []
                for index in range(4000):
                    # The simulation publishes a fresh position every 20 ms.
                    sample_time = (index//20)*.020
                    position = self.bounded_step(reference, [speed*sample_time, 0., 0.])
                    if index >= 1000:
                        errors.append(abs(position[0]-speed*(index+1)*self.dt))
                        speeds.append(reference.linear_velocity[0])
                self.assertLess(max(errors), .004)
                self.assertAlmostEqual(float(np.mean(speeds)), speed, delta=.002)
                self.assertGreater(min(speeds), .5*speed)

    def test_step_settles_without_persistent_motion(self):
        reference = self.reference()
        target = np.array([.08, -.06, .1])
        for _ in range(6000):
            self.bounded_step(reference, target)
        self.assertLess(np.linalg.norm(reference.position-target), .0002)
        self.assertLess(np.linalg.norm(reference.linear_velocity), .001)
        initial = reference.position.copy()
        for _ in range(1000):
            self.bounded_step(reference, target)
        self.assertLess(np.linalg.norm(reference.position-initial), .0002)

    def test_zero_dt_preserves_motion_and_invalid_dt_is_rejected(self):
        reference = self.reference()
        for _ in range(50):
            reference.update([.1, 0., 0.], self.quaternion, self.dt)
        before = (reference.position.copy(), reference.quaternion.copy(),
                  reference.linear_velocity.copy())
        position, quaternion = reference.update([-.1, 0., 0.], self.quaternion, 0.)
        np.testing.assert_array_equal(position, before[0])
        np.testing.assert_array_equal(quaternion, before[1])
        np.testing.assert_array_equal(reference.linear_velocity, before[2])
        for dt in (-.001, float('nan'), float('inf')):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                reference.update([0., 0., 0.], self.quaternion, dt)

    def test_invalid_acceleration_limit_is_rejected(self):
        for acceleration in (-.1, float('nan'), float('inf')):
            with self.subTest(acceleration=acceleration), self.assertRaises(ValueError):
                fr3.PoseReference([0., 0., 0.], self.quaternion,
                                  max_linear_acceleration=acceleration)

    def test_toggling_acceleration_limit_does_not_restore_stale_motion(self):
        reference = self.reference()
        target = [.15, 0., 0.]
        for _ in range(300):
            self.bounded_step(reference, target)
        self.assertGreater(np.linalg.norm(reference.linear_velocity), .1)
        reference.max_linear_acceleration = 0.
        for _ in range(2000):
            reference.update(target, self.quaternion, self.dt)
        self.assertLess(np.linalg.norm(reference.linear_velocity), 1e-6)
        reference.max_linear_acceleration = self.acceleration_limit
        for _ in range(500):
            self.bounded_step(reference, target)
            self.assertLess(np.linalg.norm(reference.position-target), 1e-6)

    def test_legacy_defaults_preserve_recorded_pose_sequence(self):
        """These outputs were captured before adding acceleration limiting."""
        commands = [([.03, .04, 0.], .02), ([.001, .002, .001], .01),
                    ([-.02, .01, .04], .03)]
        positions = [
            [.0012, .0016, 0.],
            [.0011637461506155964, .0016725076987688073, .00018126924692201817],
            [-.00022082924990715408, .002217309214827056, .0027862917551487515]]
        quaternions = [
            [0., 0., .004999979166692708, .9999875000260416],
            [0., 0., .007499929687697754, .9999718751318357],
            [0., 0., .014999437506328091, .9998875021093593]]
        target_q = [0., 0., np.sqrt(.5), np.sqrt(.5)]
        for settings in ({}, {'max_linear_acceleration': 0.}):
            with self.subTest(settings=settings):
                reference = fr3.PoseReference([0., 0., 0.], self.quaternion, **settings)
                for (target, dt), position, quaternion in zip(commands, positions, quaternions):
                    actual_position, actual_quaternion = reference.update(target, target_q, dt)
                    np.testing.assert_allclose(actual_position, position, atol=1e-14, rtol=0.)
                    np.testing.assert_allclose(actual_quaternion, quaternion, atol=1e-14, rtol=0.)


if __name__ == "__main__":
    unittest.main()
