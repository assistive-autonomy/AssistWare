"""RAM-only NUC command worker. Importing this module never connects to hardware."""
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
import uuid

JOINTS = tuple(f'clare_fr3_joint{i}' for i in range(1, 8))
LOWER = (-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, .5445, -3.0159)
UPPER = (2.7437, 1.7837, 2.9007, -.1518, 2.8065, 4.5169, 3.0159)
CONTROLLER = 'joint_impedance_controller'
TARGET_TOPIC = '/clare/target_joint'
WORKER_LOCK = '\0assistware.fr3_control.clare'
IMPEDANCE_PARAMETERS = {
    'joints': list(JOINTS), 'nullspace.projector_type': 'none',
    'nullspace.stiffness': 5., 'nullspace.damping': .5, 'nullspace.max_tau': 5.,
    'limit_error': True, 'limit_torques': True, 'max_delta_tau': .5,
    'use_gravity_compensation': False, 'use_coriolis_compensation': True,
    'use_friction': True, 'stop_commands': False, 'noise.add_random_noise': False,
    **{'task.k_'+axis: 0. for axis in ('pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z')},
    **{'task.d_'+axis: -1. for axis in ('pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z')},
}
# CookED weights with the actual prefixed names. Joint 7 uses K=100, D=10:
# its original K=50, D=5 settled 0.0137 rad short of the 0.01 rad requirement.
WEIGHT_PARAMETERS = {f'nullspace.weights.{name}.value': weight for name, weight in
                     zip(JOINTS, (150., 150., 150., 150., 50., 30., 20.))}


def finite_vector(values, size):
    if (not isinstance(values, (list, tuple)) or len(values) != size
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
        raise ValueError(f'Expected {size} finite numeric values')
    return list(map(float, values))


def validate(payload, current, velocity, age):
    """Validate again on the NUC against its latest measured arm state."""
    required = {'id', 'names', 'positions', 'duration'}
    if not isinstance(payload, dict) or not required <= payload.keys() or payload.keys()-required-{'gripper'}:
        raise ValueError('Malformed command fields')
    identifier, names = payload['id'], payload['names']
    if not isinstance(identifier, str) or not identifier or len(identifier) > 100:
        raise ValueError('Invalid command identifier')
    if (not isinstance(names, list) or len(names) != 7
            or any(not isinstance(name, str) for name in names) or set(names) != set(JOINTS)):
        raise ValueError('Exactly the seven named FR3 arm joints are required')
    positions = finite_vector(payload['positions'], 7)
    target = [positions[names.index(name)] for name in JOINTS]
    q, dq = finite_vector(current, 7), finite_vector(velocity, 7)
    duration = payload['duration']
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 8 <= duration <= 60:
        raise ValueError('Duration must be between 8 and 60 seconds')
    if type(age) not in (int, float) or not math.isfinite(age) or not -.05 <= age <= .5:
        raise ValueError('Fresh measured joint feedback is required')
    if max(map(abs, dq)) > .02:
        raise ValueError('The arm must be stationary before a command')
    for actual, goal, low, high in zip(q, target, LOWER, UPPER):
        if not low <= actual <= high or not low+.01 <= goal <= high-.01:
            raise ValueError('Joint position exceeds the FR3 limits or 0.01 rad margin')
        delta = abs(goal-actual)
        if delta > .5:
            raise ValueError('A command may move each joint by at most 0.5 rad')
        if (1.875*delta/duration > .15 or 5.774*delta/duration**2 > .3
                or 60*delta/duration**3 > 1.):
            raise ValueError('Trajectory exceeds the conservative motion bounds')
    hand = payload.get('gripper')
    if hand not in (None, 'open', 'close'):
        raise ValueError('Gripper command must be open, close or omitted')
    return dict(id=identifier, names=list(JOINTS), positions=target,
                duration=float(duration), gripper=hand)


def check_controllers(controllers):
    """Never take command interfaces from another active controller."""
    target = None
    for controller in controllers:
        if controller.name == CONTROLLER:
            if controller.type != 'crisp_controllers/CartesianController':
                raise RuntimeError('Unexpected joint impedance controller type')
            target = controller
        elif controller.state == 'active' and (
                controller.claimed_interfaces or controller.required_command_interfaces):
            raise RuntimeError(f'Another command controller is active: {controller.name}')
    return target


def check_impedance_configuration(controller, parameters, check_weights=True):
    """Only the existing CookED joint-only, torque-limited configuration is accepted."""
    expected = {name+'/effort' for name in JOINTS}
    compatible = controller is not None and controller.state in ('inactive', 'active')
    if compatible:
        required, claimed = controller.required_command_interfaces, controller.claimed_interfaces
        compatible = (len(required) == 7 and set(required) == expected
            and ((controller.state == 'inactive' and not claimed)
                 or (controller.state == 'active' and len(claimed) == 7 and set(claimed) == expected)))
    if not compatible:
        raise RuntimeError('CookED joint_impedance_controller must expose exactly seven effort interfaces')
    required = IMPEDANCE_PARAMETERS | (WEIGHT_PARAMETERS if check_weights else {})
    for key, value in required.items():
        if parameters.get(key) != value:
            raise RuntimeError(f'Unexpected {CONTROLLER} parameter: {key}={parameters.get(key)!r}')


def interpolate(start, target, elapsed, duration):
    phase = min(1., max(0., elapsed/duration))
    blend = phase**3*(10.+phase*(-15.+6.*phase))
    return [a+(b-a)*blend for a, b in zip(start, target)]


def require_realtime():
    try:
        enabled = Path('/sys/kernel/realtime').read_text().strip() == '1'
    except OSError:
        enabled = False
    if not enabled:
        raise RuntimeError(f'NUC running {os.uname().release} is not PREEMPT_RT; '
                           'boot the installed RT kernel before physical commands')


def execute(payload, stop):
    try:
        require_realtime()
    except RuntimeError as error:
        print(json.dumps(dict(id=payload.get('id', ''), status='failed', message=str(error))), flush=True)
        return 1
    # Linux abstract sockets are RAM-only and scoped to this NUC/container.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as lease:
        try:
            lease.bind(WORKER_LOCK)
        except OSError:
            print(json.dumps(dict(id=payload.get('id', ''), status='failed',
                                  message='Another robot command worker is active')), flush=True)
            return 1
        return _execute_locked(payload, stop)


def _execute_locked(payload, stop):
    # ROS imports are deliberately below the explicit execution boundary.
    import rclpy
    from action_msgs.msg import GoalStatus
    from action_msgs.srv import CancelGoal
    from builtin_interfaces.msg import Duration
    from controller_manager_msgs.srv import ListControllers, SwitchController
    from franka_msgs.action import Move
    from geometry_msgs.msg import WrenchStamped
    from rcl_interfaces.srv import GetParameters, SetParametersAtomically
    from rclpy.action import ActionClient
    from rclpy.duration import Duration as RosDuration
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter, parameter_value_to_python
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState
    from unique_identifier_msgs.msg import UUID

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('assistware_command_worker')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    latest, clients = {}, {}
    owned_goal = result_future = pending_goal = cancel_client = requested_uuid = None
    preparation_deadline = time.monotonic()+20.
    arm_owned = False
    publisher = node.create_publisher(JointState, TARGET_TOPIC, 1)
    wrench_publisher = node.create_publisher(WrenchStamped, '/clare/target_wrench', 1)

    def emit(status, message):
        try:
            print(json.dumps(dict(id=payload.get('id', ''), status=status, message=message)), flush=True)
        except BrokenPipeError:
            stop.set()

    def check_stop():
        if stop.is_set():
            raise InterruptedError('Command canceled or connection closed')

    def wait(future, timeout, cancelable=True, label='Controller response'):
        deadline = time.monotonic()+timeout
        while not future.done():
            if cancelable:
                check_stop()
            if not rclpy.ok() or time.monotonic() >= deadline:
                raise TimeoutError(label+' timed out')
            executor.spin_once(timeout_sec=.05)
        result = future.result()
        if result is None:
            raise RuntimeError(label+' returned no response')
        return result

    def service(kind, suffix, request, cleanup=False):
        remaining = 4. if cleanup else min(5., preparation_deadline-time.monotonic())
        if remaining <= 0:
            raise TimeoutError('Controller preparation timed out')
        key = suffix if suffix.startswith('/') else '/clare/controller_manager/'+suffix
        if key not in clients:
            clients[key] = node.create_client(kind, key)
        client = clients[key]
        deadline = time.monotonic()+remaining
        while not client.wait_for_service(timeout_sec=.05):
            if not cleanup:
                check_stop()
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Service unavailable: {key}')
        if not cleanup:
            check_stop()
        return wait(client.call_async(request), max(.01, deadline-time.monotonic()),
                    cancelable=not cleanup, label=key)

    def sample_stamp(kind):
        stamp = latest[kind].header.stamp
        return stamp.sec*10**9+stamp.nanosec

    def measured(kind, timeout=3., cleanup=False, after=None):
        deadline = time.monotonic()+timeout
        names = JOINTS if kind == 'arm' else ('fr3_finger_joint1', 'fr3_finger_joint2')
        while time.monotonic() < deadline:
            if not cleanup:
                check_stop()
            message = latest.get(kind)
            if message is not None:
                stamp = message.header.stamp
                age = (node.get_clock().now().nanoseconds-stamp.sec*10**9-stamp.nanosec)/1e9
                if (-.05 <= age <= .5 and (after is None or sample_stamp(kind) > after)
                        and len(set(message.name)) == len(message.name)):
                    lookup = dict(zip(message.name, message.position))
                    keys = [name if name in lookup else 'clare_'+name for name in names]
                    if len(message.position) == len(message.name) and all(key in lookup for key in keys):
                        q = finite_vector([lookup[key] for key in keys], len(names))
                        if len(message.velocity) == len(message.name):
                            speeds = dict(zip(message.name, message.velocity))
                            return q, finite_vector([speeds[key] for key in keys], len(names)), age
            executor.spin_once(timeout_sec=.05)
        raise RuntimeError(f'Fresh complete {kind} feedback is unavailable')

    def exclusive_targets():
        for topic, own in ((TARGET_TOPIC, 1), ('/clare/target_wrench', 1), ('/clare/target_pose', 0)):
            if node.count_publishers(topic) != own:
                raise RuntimeError('Another publisher can command CRISP: '+topic)

    def publish_target(q):
        # This installed CRISP parser uses array order, not names. Zero velocity
        # leaves a fixed bounded target even if this process disappears abruptly.
        publisher.publish(JointState(name=list(JOINTS), position=q, velocity=[0.]*7))

    def stop_arm():
        nonlocal arm_owned
        if not arm_owned:
            return
        request = SwitchController.Request()
        request.deactivate_controllers = [CONTROLLER]
        request.strictness = SwitchController.Request.STRICT
        request.timeout = Duration(sec=3)
        if not service(SwitchController, 'switch_controller', request, cleanup=True).ok:
            raise RuntimeError('Arm controller deactivation was not confirmed; check Desk')
        controllers = service(ListControllers, 'list_controllers', ListControllers.Request(), cleanup=True).controller
        target = next((c for c in controllers if c.name == CONTROLLER), None)
        if target is None or target.state != 'inactive':
            raise RuntimeError('Arm controller is not confirmed inactive; check Desk')
        arm_owned = False
        deadline, stable_since = time.monotonic()+3., None
        previous = node.get_clock().now().nanoseconds
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.02)
            _, dq, _ = measured('arm', timeout=.3, cleanup=True, after=previous)
            previous = sample_stamp('arm')
            if max(map(abs, dq)) <= .01:
                stable_since = previous if stable_since is None else stable_since
                if previous-stable_since >= 200_000_000:
                    return
            else:
                stable_since = None
        raise RuntimeError('Arm deactivated but stationary feedback was not confirmed; check Desk')

    def result_is_terminal(future):
        try:
            return (future is not None and future.done()
                    and getattr(future.result(), 'status', None) in (4, 5, 6))
        except Exception:
            return False  # A broken result future does not establish that motion ended.

    def terminal(handle, future, timeout, cancelable=True, label='Motion completion'):
        deadline = time.monotonic()+timeout
        while handle.status not in (4, 5, 6) and not result_is_terminal(future):
            if cancelable:
                check_stop()
                if future is not None and future.done():
                    raise RuntimeError(label+' returned no valid terminal result')
            if not rclpy.ok() or time.monotonic() >= deadline:
                raise TimeoutError(label+' timed out')
            executor.spin_once(timeout_sec=.05)

    def action(client, goal, timeout, name):
        nonlocal owned_goal, result_future, pending_goal, cancel_client, requested_uuid
        deadline = time.monotonic()+3.
        while not client.wait_for_server(timeout_sec=.05):
            check_stop()
            if time.monotonic() >= deadline:
                raise TimeoutError('Motion action server is unavailable: '+name)
        check_stop()
        # Resolve the acceptance before responding to EOF: otherwise an accepted
        # goal could be left running without its handle during cancellation.
        requested_uuid = UUID(uuid=list(uuid.uuid4().bytes))
        cancel_client = node.create_client(CancelGoal, name+'/_action/cancel_goal')
        pending_goal = client.send_goal_async(goal, goal_uuid=requested_uuid)
        owned_goal = wait(pending_goal, 3., cancelable=False, label=name+' goal acceptance')
        if not owned_goal.accepted:
            owned_goal = pending_goal = None
            raise RuntimeError('Motion controller rejected the goal')
        result_future = owned_goal.get_result_async()
        terminal(owned_goal, result_future, timeout, label=name+' completion')
        # Some deployed action servers publish completion without replying to the
        # original deferred result request. Read the same UUID's cached result;
        # never resend the motion goal. The original future also covers instant
        # goals whose status arrived before their acceptance response.
        if not result_future.done():
            result_future = owned_goal.get_result_async()
        check_stop()
        result = wait(result_future, 3., label=name+' result')
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            detail = getattr(result.result, 'error_string', '') or getattr(result.result, 'error', '')
            raise RuntimeError(f'{name} failed: status {result.status}, '
                               f'code {getattr(result.result, "error_code", "n/a")}: {detail}')
        owned_goal = result_future = pending_goal = requested_uuid = None
        return result.result

    def cancel_owned():
        nonlocal owned_goal, result_future
        if owned_goal is None and pending_goal is not None:
            try:
                owned_goal = wait(pending_goal, 2., cancelable=False, label='Owned goal acceptance')
            except Exception:
                # The server may have accepted the goal despite a lost reply.
                # Cancel that exact UUID; never cancel someone else's motion.
                request = CancelGoal.Request()
                request.goal_info.goal_id = requested_uuid
                if not cancel_client.wait_for_service(timeout_sec=1.):
                    raise RuntimeError('Goal acceptance and cancellation are unconfirmed; check Desk')
                response = wait(cancel_client.call_async(request), 2., cancelable=False,
                                label='Owned goal UUID cancellation')
                detail = 'requested' if response.goals_canceling else 'not confirmed'
                raise RuntimeError(f'Acceptance reply lost; cancellation {detail}, completion unconfirmed; check Desk')
        if owned_goal is None or not owned_goal.accepted:
            return
        if owned_goal.status in (4, 5, 6) or result_is_terminal(result_future):
            return  # A failed result lookup must not cancel an already finished goal.
        response = wait(owned_goal.cancel_goal_async(), 3., cancelable=False,
                        label='Owned goal cancellation')
        if not response.goals_canceling and owned_goal.status not in (4, 5, 6):
            raise RuntimeError('Cancellation was not confirmed; check robot state in Desk')
        terminal(owned_goal, result_future, 3., cancelable=False,
                 label='Owned goal completion after cancellation')

    def arrived(kind, target, tolerance, speed, timeout=5.):
        deadline, stable_since = time.monotonic()+timeout, None
        previous = node.get_clock().now().nanoseconds
        while time.monotonic() < deadline:
            check_stop()
            exclusive_targets()
            executor.spin_once(timeout_sec=.01)
            q, dq, _ = measured(kind, timeout=.3, after=previous)
            previous = sample_stamp(kind)
            if max(abs(a-b) for a, b in zip(q, target)) <= tolerance and max(map(abs, dq)) <= speed:
                stable_since = previous if stable_since is None else stable_since
                if previous-stable_since >= 300_000_000:
                    return
            else:
                stable_since = None
        raise RuntimeError(f'{kind} did not reach the measured target tolerance')

    for kind, topic in (('arm', '/clare/joint_state_broadcaster/joint_states'),
                        ('hand', '/clare/franka_gripper/joint_states')):
        node.create_subscription(JointState, topic, lambda msg, key=kind: latest.__setitem__(key, msg),
                                 qos_profile_sensor_data)
    try:
        q, dq, age = measured('arm')
        command = validate(payload, q, dq, age)
        if command['gripper'] is not None:
            measured('hand')
        target = check_controllers(service(ListControllers, 'list_controllers', ListControllers.Request()).controller)
        if target is None or target.state != 'inactive':
            raise RuntimeError('The CookED joint_impedance_controller must be inactive before each command')
        request = GetParameters.Request()
        request.names = list(IMPEDANCE_PARAMETERS | WEIGHT_PARAMETERS)
        def parameters():
            result = service(GetParameters, '/clare/'+CONTROLLER+'/get_parameters', request)
            return dict(zip(request.names, map(parameter_value_to_python, result.values)))
        actual = parameters()
        check_impedance_configuration(target, actual, check_weights=False)
        # Apply the joint weights only while inactive; installed files stay
        # untouched. Read back all configuration before motion.
        if any(actual.get(key) != value for key, value in WEIGHT_PARAMETERS.items()):
            change = SetParametersAtomically.Request()
            change.parameters = [Parameter(key, value=value).to_parameter_msg()
                                 for key, value in WEIGHT_PARAMETERS.items()]
            result = service(SetParametersAtomically, '/clare/'+CONTROLLER+'/set_parameters_atomically', change)
            if not result.result.successful:
                raise RuntimeError('Could not apply CookED joint weights: '+result.result.reason)
        check_impedance_configuration(target, parameters())
        deadline = time.monotonic()+3.
        while publisher.get_subscription_count() == 0 or wrench_publisher.get_subscription_count() == 0:
            check_stop()
            if time.monotonic() >= deadline:
                raise RuntimeError('CRISP command subscribers are unavailable')
            executor.spin_once(timeout_sec=.05)
        exclusive_targets()
        # Inactive CRISP instances retain pending target buffers. Replace both
        # buffers before activation, including any old external wrench command.
        start, dq, age = measured('arm')
        command = validate(payload, start, dq, age)
        for _ in range(10):
            check_stop()
            publish_target(start)
            wrench_publisher.publish(WrenchStamped())
            executor.spin_once(timeout_sec=.01)
        for output in (publisher, wrench_publisher):
            if not output.wait_for_all_acked(timeout=RosDuration(seconds=1.)):
                raise RuntimeError('CRISP seed delivery was not acknowledged')
        exclusive_targets()
        q, dq, age = measured('arm')
        validate(payload, q, dq, age)
        if age > .15 or max(abs(a-b) for a, b in zip(q, start)) > .005:
            raise RuntimeError('Arm moved or feedback aged while preparing the controller')
        request_switch = SwitchController.Request()
        request_switch.activate_controllers = [CONTROLLER]
        request_switch.strictness = SwitchController.Request.STRICT
        request_switch.activate_asap = True
        request_switch.timeout = Duration(sec=3)
        arm_owned = True  # A lost activation reply must still trigger cleanup.
        if not service(SwitchController, 'switch_controller', request_switch).ok:
            raise RuntimeError('Could not activate CookED joint impedance controller')
        target = check_controllers(service(ListControllers, 'list_controllers', ListControllers.Request()).controller)
        if target is None or target.state != 'active':
            raise RuntimeError('Joint impedance controller activation was not confirmed')
        check_impedance_configuration(target, parameters())
        publish_target(start)
        arrived('arm', start, .01, .01)
        emit('running', 'Following seven joint targets through CookED CRISP')
        started, previous = time.monotonic(), time.monotonic()
        last = start
        while True:
            check_stop()
            exclusive_targets()
            now = time.monotonic()
            if now-previous > .15:
                raise RuntimeError('Joint target update stalled; stopping the arm')
            q, dq, age = measured('arm', timeout=.1)
            if age > .15 or max(abs(a-b) for a, b in zip(q, last)) > .05 or max(map(abs, dq)) > .2:
                raise RuntimeError('Measured arm feedback exceeded the tracking or speed bound')
            last = interpolate(start, command['positions'], now-started, command['duration'])
            publish_target(last)
            previous = now
            if now-started >= command['duration']:
                break
            # Wall-clock sampling is only a high-level equilibrium target here;
            # the installed C++ impedance controller runs the real-time torque loop.
            until = now+.01
            while time.monotonic() < until:
                check_stop()
                executor.spin_once(timeout_sec=max(0., min(.01, until-time.monotonic())))
        arrived('arm', command['positions'], .01, .01)
        if command['gripper'] is not None:
            check_stop()
            move = Move.Goal()
            move.width, move.speed = (.08 if command['gripper'] == 'open' else 0.), .02
            emit('running', 'Arm reached target; moving gripper')
            name = '/clare/franka_gripper/move'
            result = action(ActionClient(node, Move, name), move, 12., name)
            if not result.success:
                raise RuntimeError('Gripper move failed: '+result.error)
            arrived('hand', [move.width/2]*2, .0005, .005)
            arrived('arm', command['positions'], .01, .01)
        stop_arm()
        arrived('arm', command['positions'], .01, .01)
        emit('succeeded', 'Measured arm and requested gripper targets reached; controller inactive')
        return 0
    except BaseException as error:
        cleanup_errors = []
        for cleanup in (cancel_owned, stop_arm):
            try:
                cleanup()
            except Exception as cancellation:
                cleanup_errors.append(str(cancellation))
        if cleanup_errors:
            emit('failed', f'{error}; '+ '; '.join(cleanup_errors))
        else:
            emit('canceled' if isinstance(error, InterruptedError) else 'failed', str(error))
        return 1
    finally:
        executor.shutdown(timeout_sec=1.)
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    payload = json.loads(sys.argv[1])
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    def disconnected():
        while os.read(sys.stdin.fileno(), 1):
            pass
        stop.set()
    threading.Thread(target=disconnected, daemon=True).start()
    return execute(payload, stop)


if __name__ == '__main__':
    raise SystemExit(main())
