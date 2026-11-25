"""Cartesian command maths without ROS, SSH or robot access."""
import importlib.util
import math
from pathlib import Path

import pytest


PATH = Path(__file__).parents[1]/'scripts/cartesian_velocity.py'
SPEC = importlib.util.spec_from_file_location('cartesian_velocity_under_test', PATH)
MATH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MATH)
IDENTITY = [0., 0., 0., 1.]


def norm(values):
    return math.sqrt(sum(value*value for value in values))


def test_zero_velocity_preserves_pose_without_aliasing_callers_or_returned_values():
    position, quaternion = [.4, -.2, .5], IDENTITY.copy()
    integrator = MATH.PoseIntegrator(position, quaternion)
    position[0], quaternion[0] = 999., 999.
    result, rotation = integrator.step([0.]*6, .01)
    assert result == [.4, -.2, .5] and rotation == IDENTITY
    result[0], rotation[0] = 999., 999.
    assert integrator.position == [.4, -.2, .5] and integrator.quaternion == IDENTITY


@pytest.mark.parametrize('values', [[], [0.]*5, [True]+[0.]*5, [float('nan')]+[0.]*5,
    [0.]*5+[float('inf')]])
def test_malformed_or_nonfinite_velocity_is_rejected(values):
    with pytest.raises(ValueError):
        MATH.validate_velocity(values)


@pytest.mark.parametrize('values', [
    [-.02, 0., -.001, -.01, 0., -.02],
    [.03, .04, 0., .2, .3, .4],
    [1e308, -1e308, 1e308, 1e308, -1e308, 1e308],
])
def test_finite_commands_have_no_custom_linear_or_angular_speed_cap(values):
    assert MATH.validate_velocity(values) == values


@pytest.mark.parametrize('dt', [0., -.01, .05001, float('nan'), float('inf'), True])
def test_stalled_or_invalid_interval_does_not_modify_the_target(dt):
    integrator = MATH.PoseIntegrator([0.]*3, IDENTITY)
    with pytest.raises(ValueError, match='interval'):
        integrator.step([.01, 0., 0., 0., 0., 0.], dt)
    assert integrator.position == [0.]*3 and integrator.quaternion == IDENTITY
    assert integrator.velocity == [0.]*6


@pytest.mark.parametrize('position,quaternion', [
    ([float('nan'), 0., 0.], IDENTITY), ([0., 0.], IDENTITY),
    ([0.]*3, [0.]*4), ([0.]*3, [0., 0., 0., 2.]),
    ([0.]*3, [0., 0., 0., float('inf')]),
])
def test_invalid_initial_pose_is_rejected(position, quaternion):
    with pytest.raises(ValueError):
        MATH.PoseIntegrator(position, quaternion)


def test_acceleration_limits_apply_to_vector_norms_and_stop_ramps_to_rest():
    integrator = MATH.PoseIntegrator([0.]*3, IDENTITY)
    command = [.02/math.sqrt(3)]*3+[.1/math.sqrt(3)]*3
    previous = integrator.velocity.copy()
    for _ in range(45):
        integrator.step(command, .01)
        delta = [a-b for a, b in zip(integrator.velocity, previous)]
        assert norm(delta[:3]) <= MATH.LINEAR_ACCEL*.01+1e-12
        assert norm(delta[3:]) <= MATH.ANGULAR_ACCEL*.01+1e-12
        assert norm(integrator.velocity[:3]) <= norm(command[:3])+1e-12
        assert norm(integrator.velocity[3:]) <= norm(command[3:])+1e-12
        previous = integrator.velocity.copy()
    for _ in range(45):
        integrator.step([0.]*6, .01)
        delta = [a-b for a, b in zip(integrator.velocity, previous)]
        assert norm(delta[:3]) <= MATH.LINEAR_BRAKE*.01+1e-12
        assert norm(delta[3:]) <= MATH.ANGULAR_ACCEL*.01+1e-12
        previous = integrator.velocity.copy()
    assert integrator.velocity == [0.]*6


def test_base_frame_translation_and_rotation_are_independent_of_initial_tool_axes():
    # Initial tool x points along base y. Base x translation must still change x;
    # base x rotation left-multiplies a pre-existing 90-degree base-z rotation.
    initial = [0., 0., math.sqrt(.5), math.sqrt(.5)]
    integrator = MATH.PoseIntegrator([0.]*3, initial)
    position, quaternion = integrator.step([.02, 0., 0., .1, 0., 0.], .02)
    assert position == pytest.approx([.00001, 0., 0.])
    angle = .5*MATH.ANGULAR_ACCEL*.02**2
    expected = [math.sin(angle/2)*initial[3], -math.sin(angle/2)*initial[2],
                math.cos(angle/2)*initial[2], math.cos(angle/2)*initial[3]]
    assert quaternion == pytest.approx(expected)


@pytest.mark.parametrize('dt', [.01, .05])
def test_reversal_brakes_before_accelerating_in_the_opposite_direction(dt):
    integrator = MATH.PoseIntegrator([0.]*3, IDENTITY)
    for _ in range(round(2/dt)):
        integrator.step([.08, 0., 0., 0., 0., 0.], dt)
    start = integrator.position[0]
    peak = start
    for _ in range(round(2.5/dt)):
        previous = integrator.velocity[0]
        integrator.step([-.08, 0., 0., 0., 0., 0.], dt)
        peak = max(peak, integrator.position[0])
        if previous <= 0.:
            assert previous-integrator.velocity[0] <= MATH.LINEAR_ACCEL*dt+1e-12
    assert peak-start == pytest.approx(.08**2/(2*MATH.LINEAR_BRAKE))
    assert integrator.velocity[0] == pytest.approx(-.08)


def test_pose_distance_uses_shortest_quaternion_rotation():
    q = [0., math.sin(.7), 0., math.cos(.7)]
    assert MATH.pose_error([1., 2., 3.], q, [1., 2., 3.], [-v for v in q]) == pytest.approx((0., 0.))
    assert MATH.pose_error([0.]*3, IDENTITY, [.03, .04, 0.], [0., 0., math.sin(.1), math.cos(.1)]) == pytest.approx((.05, .2))


def test_timestep_independence_constant_base_twist_and_quaternion_normalisation():
    results = []
    for dt, count in ((.01, 100), (.02, 50), (.05, 20)):
        integrator = MATH.PoseIntegrator([0.]*3, IDENTITY)
        for _ in range(count):
            integrator.step([.02, 0., 0., 0., 0., .1], dt)
            assert norm(integrator.quaternion) == pytest.approx(1., abs=1e-14)
        results.append(integrator)
    for integrator in results:
        # Both requested speeds ramp for .4 seconds, then remain constant.
        assert integrator.position == pytest.approx([.016, 0., 0.], abs=1e-13)
        assert MATH.pose_error([0.]*3, IDENTITY, [0.]*3, integrator.quaternion)[1] == pytest.approx(.08, abs=1e-13)


def test_integration_can_exceed_previous_speed_and_session_displacement_caps():
    integrator = MATH.PoseIntegrator([.4, -.2, .5], IDENTITY)
    for _ in range(1000):
        integrator.step([.03, 0., 0., 0., 0., .2], .01)
    distance, angle = MATH.pose_error([.4, -.2, .5], IDENTITY,
                                    integrator.position, integrator.quaternion)
    assert distance > .1 and angle > .3
    assert integrator.velocity == pytest.approx([.03, 0., 0., 0., 0., .2])
    assert norm(integrator.quaternion) == pytest.approx(1.)


def test_large_finite_commands_keep_acceleration_ramping_numerically_finite():
    integrator = MATH.PoseIntegrator([0.]*3, IDENTITY)
    position, quaternion = integrator.step([1e308, -1e308, 1e308]*2, .01)
    assert all(math.isfinite(value) for value in position+quaternion+integrator.velocity)
    assert norm(integrator.velocity[:3]) == pytest.approx(MATH.LINEAR_ACCEL*.01)
    assert norm(integrator.velocity[3:]) == pytest.approx(MATH.ANGULAR_ACCEL*.01)
    assert norm(position) > 0


def test_arithmetic_overflow_is_rejected_without_mutating_the_last_valid_state():
    integrator = MATH.PoseIntegrator([.4, -.2, .5], IDENTITY)
    integrator.velocity = [-1e308, 0., 0., 0., 0., 0.]
    before = (integrator.position.copy(), integrator.quaternion.copy(), integrator.velocity.copy())
    with pytest.raises(ValueError, match='finite'):
        integrator.step([1e308, 0., 0., 0., 0., 0.], .01)
    assert (integrator.position, integrator.quaternion, integrator.velocity) == before


@pytest.mark.parametrize('error,velocity', [
    ([-.001, 0.], [0.]*6), ([0.], [0.]*6), ([0., math.inf], [0.]*6),
    ([math.nan, 0.], [0.]*6), ([True, 0.], [0.]*6),
    ([0., 0.], [0.]*5), ([0., 0.], [math.nan]+[0.]*5),
])
def test_tracking_governor_rejects_invalid_feedback(error, velocity):
    with pytest.raises(ValueError):
        MATH.tracking_scale(error, velocity, [0.]*6)


def test_tracking_governor_uses_one_scale_for_both_pose_errors_and_reserves_braking():
    command = [.06, 0., 0., 0., 0., .05]
    def scale(error, velocity=None):
        return MATH.tracking_scale(error, velocity or [0.]*6, command)
    assert scale([0., 0.]) == 1.
    linear = scale([.02, 0.])
    angular = scale([0., .09])
    assert 0 < linear < 1 and 0 < angular < 1
    assert scale([.02, .09]) == min(linear, angular)
    assert scale([.02, .09], [.01, 0., 0., 0., 0., .12]) < min(linear, angular)
    assert scale([.024, 0.]) == 0.
    assert scale([0., .12]) == 0.
    assert scale([0., 0.], [1.7e308]*6) == 0.


@pytest.mark.parametrize('dt', [.01, .05])
@pytest.mark.parametrize('command', [
    [.2, 0., 0., 0., 0., 0.], [0., 0., 0., .5, .5, .5],
    [.2, -.3, .1, .5, -.5, .5], [1e308]*6,
])
def test_tracking_governor_brakes_before_hard_bounds_when_measured_pose_does_not_follow(dt, command):
    integrator = MATH.PoseIntegrator([0.]*3, IDENTITY)
    for _ in range(round(10/dt)):
        error = MATH.pose_error(integrator.position, integrator.quaternion, [0.]*3, IDENTITY)
        scale = MATH.tracking_scale(error, integrator.velocity, command)
        integrator.step([value*scale for value in command], dt)
        error = MATH.pose_error(integrator.position, integrator.quaternion, [0.]*3, IDENTITY)
        assert all(value < limit for value, limit in zip(error, MATH.TRACKING_LIMITS))
    assert max(map(abs, integrator.velocity)) < 1e-6
    assert scale < 1e-6


def test_tracking_governor_resumes_mixed_twist_when_delayed_feedback_catches_up():
    integrator = MATH.PoseIntegrator([0.]*3, IDENTITY)
    measured_position, measured_angle = [0.]*3, 0.
    command, scales = [.01, 0., 0., 0., 0., .05], []
    for sample in range(1500):
        measured_quaternion = [0., 0., math.sin(measured_angle/2), math.cos(measured_angle/2)]
        error = MATH.pose_error(integrator.position, integrator.quaternion,
                               measured_position, measured_quaternion)
        scale = MATH.tracking_scale(error, integrator.velocity, command)
        scales.append(scale)
        integrator.step([value*scale for value in command], .01)
        assert all(value < limit for value, limit in zip(error, MATH.TRACKING_LIMITS))
        if sample >= 300:  # Initially blocked; then measurements follow with 0.15 s lag.
            measured_position[0] += (integrator.position[0]-measured_position[0])*(1-math.exp(-.01/.15))
            target_angle = 2*math.atan2(integrator.quaternion[2], integrator.quaternion[3])
            measured_angle += (target_angle-measured_angle)*(1-math.exp(-.01/.15))
    assert min(scales[:300]) < .5
    assert min(scales[-100:]) > .99
    assert integrator.velocity == pytest.approx(command)
    assert integrator.position[0] > .1
