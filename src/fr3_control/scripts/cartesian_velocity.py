"""Base-frame twist integration; no ROS, transport or hardware access."""
import math


LINEAR_ACCEL = .05  # m/s^2
LINEAR_BRAKE = .20  # m/s^2, reduces linear target speed
ANGULAR_ACCEL = .25  # rad/s^2
MAX_DT = .05  # seconds; never integrate across a stalled update loop
TRACKING_LIMITS = (.03, .15)  # measured target lead: metres and radians


def finite_vector(values, size):
    if (not isinstance(values, (list, tuple)) or len(values) != size
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
        raise ValueError(f'Expected {size} finite numeric values')
    return list(map(float, values))


def _norm(values):
    return math.hypot(*values)


def _quaternion(values):
    result = finite_vector(values, 4)
    norm = _norm(result)
    if not math.isfinite(norm) or abs(norm-1.) > .001:
        raise ValueError('Quaternion must have unit norm')
    return [value/norm for value in result]


def _multiply(left, right):
    x, y, z, w = left
    a, b, c, d = right
    return [w*a+x*d+y*c-z*b, w*b-x*c+y*d+z*a,
            w*c+x*b-y*a+z*d, w*d-x*a-y*b-z*c]


def pose_error(position, quaternion, measured_position, measured_quaternion):
    """Shortest translation/rotation distances, invariant to quaternion sign."""
    p, measured = finite_vector(position, 3), finite_vector(measured_position, 3)
    q, other = _quaternion(quaternion), _quaternion(measured_quaternion)
    relative = _multiply(other, [-q[0], -q[1], -q[2], q[3]])
    return _norm([a-b for a, b in zip(p, measured)]), 2*math.atan2(_norm(relative[:3]), abs(relative[3]))


def validate_velocity(values):
    return finite_vector(values, 6)


def tracking_scale(error, velocity, requested):
    """Scale the twist to the speed that can brake inside the remaining lead."""
    errors = finite_vector(error, 2)
    current = validate_velocity(velocity)
    command = validate_velocity(requested)
    if any(value < 0 for value in errors):
        raise ValueError('Tracking distances must be nonnegative')
    linear_limit, angular_limit = TRACKING_LIMITS
    # Solve v*dt + v²/(2*b) <= headroom, including one extra discrete braking step.
    headroom = max(0., .8*linear_limit-errors[0]-LINEAR_BRAKE*MAX_DT**2)
    reaction = LINEAR_BRAKE*MAX_DT
    available_speed = math.sqrt(reaction**2 + 2*LINEAR_BRAKE*headroom)-reaction
    # Keep scaling well-defined even if the norm of three finite inputs overflows.
    largest = max(map(abs, command[:3]))
    linear_scale = 1.
    if largest > 0.:
        linear_scale = (available_speed/largest)/_norm([v/largest for v in command[:3]])
    # Translational drift can also occur during a rotation-only command.
    linear_lag_scale = (.8*linear_limit-errors[0])/(.3*linear_limit)
    angular_speed = _norm(current[3:])
    reserve = angular_speed*(angular_speed/(2*ANGULAR_ACCEL)+MAX_DT)+ANGULAR_ACCEL*MAX_DT**2
    angular_scale = (.8*angular_limit-errors[1]-reserve)/(.3*angular_limit)
    return max(0., min(1., linear_scale, linear_lag_scale, angular_scale))


def _slew(current, target, change):
    delta = finite_vector([b-a for a, b in zip(current, target)], 3)
    largest = max(map(abs, delta))
    if not largest:
        return current.copy()
    scaled = [value/largest for value in delta]
    length = _norm(scaled)
    if largest <= change/length:
        return target.copy()
    return finite_vector([a+change*d/length for a, d in zip(current, scaled)], 3)


def _linear_slew(current, target, dt):
    speed, requested_speed = _norm(current), _norm(target)
    # Brake through zero on reversal before accelerating in the new direction.
    if speed and sum((v/speed)*t for v, t in zip(current, target)) < 0.:
        requested_speed = 0.
    if speed > requested_speed:
        # Spend the faster braking rate only on reducing the existing magnitude.
        brake_time = min(dt, (speed-requested_speed)/LINEAR_BRAKE)
        remaining_speed = max(requested_speed, speed-LINEAR_BRAKE*brake_time)
        current = [v*(remaining_speed/speed) for v in current]
        dt -= brake_time
    return _slew(current, target, LINEAR_ACCEL*dt)


class PoseIntegrator:
    """Integrate from the previous target; twists are expressed in the base frame.

    Linear and angular velocities ramp independently. Translation and rotation
    use the interval's mean velocity; the rotation increment multiplies on the
    left because its axes belong to the fixed base, rather than the tool.
    """
    def __init__(self, position, quaternion):
        self.position = finite_vector(position, 3)
        self.quaternion = _quaternion(quaternion)
        self.velocity = [0.]*6

    def step(self, values, dt):
        target = validate_velocity(values)
        if type(dt) not in (int, float) or not math.isfinite(dt) or not 0 < dt <= MAX_DT:
            raise ValueError(f'Integration interval must be positive and at most {MAX_DT} seconds')
        velocity = (_linear_slew(self.velocity[:3], target[:3], dt)
                    + _slew(self.velocity[3:], target[3:], ANGULAR_ACCEL*dt))
        mean = [a*.5+b*.5 for a, b in zip(self.velocity, velocity)]
        position = finite_vector([a+v*dt for a, v in zip(self.position, mean[:3])], 3)
        rotation = finite_vector([value*dt for value in mean[3:]], 3)
        angle = _norm(rotation)
        scale = math.sin(angle*.5)/angle if angle else .5
        increment = [value*scale for value in rotation]+[math.cos(angle*.5)]
        quaternion = _quaternion(_multiply(increment, self.quaternion))
        if sum(a*b for a, b in zip(quaternion, self.quaternion)) < 0:
            quaternion = [-value for value in quaternion]
        self.position, self.quaternion, self.velocity = position, quaternion, velocity
        return position.copy(), quaternion.copy()
