"""Moving equilibrium damping reduces ramp lag without changing default control."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "fr3_tracking", Path(__file__).resolve().parents[1]/"scripts/fr3_node.py")
fr3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fr3)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.law = fr3.CartesianImpedance(nullspace_stiffness=0.)
        self.jacobian = np.c_[np.eye(6), np.zeros(6)]
        self.args = dict(q=np.zeros(7), dq=np.array([.1, 0., 0., 0., 0., 0., 0.]),
            position=np.zeros(3), quaternion=[0., 0., 0., 1.], jacobian=self.jacobian,
            target_position=np.zeros(3), target_quaternion=[0., 0., 0., 1.], q_null=np.zeros(7))

    def test_zero_feedforward_preserves_original_torque(self):
        for mass in (None, np.diag([2., 3., 4., .2, .3, .4, 1.])):
            with self.subTest(mass=mass):
                expected = self.law.torque(**self.args, mass=mass, dt=.001)
                actual = self.law.torque(**self.args, mass=mass, dt=.001, target_velocity=np.zeros(6))
                np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_matched_reference_motion_removes_drag_force(self):
        for mass in (None, np.eye(7)):
            old = self.law.torque(**self.args, mass=mass, dt=.001)
            moving = self.law.torque(**self.args, mass=mass, dt=.001,
                                    target_velocity=[.1, 0., 0., 0., 0., 0.])
            self.assertLess(old[0], -4.)
            self.assertLess(np.linalg.norm(moving), 1e-4)

    def test_rank_deficient_jacobian_remains_finite(self):
        args = dict(self.args, jacobian=np.zeros((6, 7)))
        torque = self.law.torque(**args, mass=np.eye(7), dt=.001,
                                target_velocity=[.8, 0., 0., 0., 0., 0.])
        self.assertTrue(np.isfinite(torque).all())

    def test_ramp_tracking_improves_with_moving_reference(self):
        errors = []
        for enabled in (False, True):
            position, velocity, dt = 0., 0., .001
            for step in range(2500):
                target = .1*(step+1)*dt
                args = dict(self.args, dq=np.r_[velocity, np.zeros(6)],
                            position=[position, 0., 0.], target_position=[target, 0., 0.])
                effort = self.law.torque(**args, mass=np.eye(7), dt=dt,
                    target_velocity=[.1, 0., 0., 0., 0., 0.] if enabled else None)
                velocity += effort[0]*dt
                position += velocity*dt
            errors.append(abs(position-target))
        self.assertGreater(errors[0], .007)
        self.assertLess(errors[1], .0002)

    def test_bad_velocity_and_gain_are_rejected(self):
        for velocity in ([0., 0., 0.], [float('nan')]*6):
            with self.assertRaises(ValueError):
                self.law.torque(**self.args, target_velocity=velocity)
        settings = dict(stiffness=[600.]*6, damping_ratio=1., nullspace_stiffness=5.,
                        filter_rate=20., max_linear_speed=.1, max_angular_speed=.5)
        for gain in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                fr3.CartesianImpedanceController._make_law(dict(settings, velocity_feedforward=gain))


if __name__ == "__main__":
    unittest.main()
