"""RAM-only Cartesian target worker; imports never connect to the robot."""
import json
import math
import os
import signal
import socket
import sys
import threading
import time
import xml.etree.ElementTree as ET

from cartesian_velocity import (MAX_DT, TRACKING_LIMITS, PoseIntegrator, pose_error,
                                tracking_scale, validate_velocity)
from remote_control import JOINTS, LOWER, UPPER, WORKER_LOCK, finite_vector, require_realtime


CONTROLLER = 'cartesian_impedance_controller'
BASE, TCP = 'base', 'clare_fr3_hand_tcp'
COMMAND_TIMEOUT = .25
PARAMETERS = {
    'joints': list(JOINTS), 'base_frame': BASE, 'end_effector_frame': TCP,
    'limit_error': True, 'limit_torques': True, 'max_delta_tau': .5,
    'use_gravity_compensation': False, 'use_coriolis_compensation': True,
    'use_local_jacobian': True, 'use_operational_space': False,
    'use_friction': False, 'stop_commands': False, 'noise.add_random_noise': False,
    'nullspace.projector_type': 'kinematic', 'nullspace.stiffness': 2.,
    'nullspace.damping': .1, 'nullspace.max_tau': 5.,
    **{'nullspace.weights.'+name+'.value': 1. for name in JOINTS},
    **{'task.k_'+axis: 400. for axis in ('pos_x', 'pos_y', 'pos_z')},
    **{'task.k_'+axis: 30. for axis in ('rot_x', 'rot_y', 'rot_z')},
    **{'task.d_'+axis: -1. for axis in ('pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z')},
}


def check_controller(controllers, parameters):
    target = None
    for controller in controllers:
        if controller.name == CONTROLLER:
            target = controller
        elif controller.state == 'active' and (
                controller.claimed_interfaces or controller.required_command_interfaces):
            raise RuntimeError('Another command controller is active: '+controller.name)
    expected = {name+'/effort' for name in JOINTS}
    if (target is None or target.type != 'crisp_controllers/CartesianController'
            or target.state not in ('inactive', 'active')
            or set(target.required_command_interfaces) != expected
            or len(target.required_command_interfaces) != 7
            or len(target.claimed_interfaces) != (7 if target.state == 'active' else 0)
            or set(target.claimed_interfaces) != (expected if target.state == 'active' else set())):
        raise RuntimeError('CookED Cartesian controller must expose exactly seven effort interfaces')
    for key, value in PARAMETERS.items():
        if parameters.get(key) != value:
            raise RuntimeError(f'Unexpected {CONTROLLER} parameter: {key}={parameters.get(key)!r}')
    return target


def check_description(description):
    """CRISP ignores pose headers, so its actual URDF root must equal our TF base."""
    root = ET.fromstring(description)
    links = {link.attrib['name'] for link in root.findall('link')}
    parents = {joint.find('child').attrib['link']: joint for joint in root.findall('joint')}
    if links-set(parents) != {BASE} or TCP not in links:
        raise RuntimeError('Robot description must have root base and the configured Franka TCP')
    child, visited = TCP, set()
    while child != BASE:
        if child in visited or child not in parents:
            raise RuntimeError('Invalid robot TCP chain')
        visited.add(child)
        joint = parents[child]
        if joint.attrib.get('type') != 'fixed' and joint.attrib['name'] not in JOINTS:
            raise RuntimeError('Uncontrolled movable joint in the TCP chain')
        child = joint.find('parent').attrib['link']


class CommandStream:
    """Remote-clock tokens prevent old SSH-buffered twists from becoming fresh."""
    def __init__(self):
        self.lock = threading.Lock()
        self.latest, self.sequence = None, -1

    def receive(self, line, now):
        if len(line) > 4096:
            raise ValueError('Oversized velocity command')
        value = json.loads(line)
        if not isinstance(value, dict) or set(value) != {'velocity', 'frame_id', 'token', 'seq'}:
            raise ValueError('Malformed velocity command')
        token, sequence = value['token'], value['seq']
        if (value['frame_id'] != BASE or type(token) not in (int, float)
                or not math.isfinite(token) or not 0 <= now-token <= .2
                or type(sequence) is not int or sequence < 0):
            raise ValueError('Velocity frame, sequence or echoed freshness token is invalid')
        velocity = validate_velocity(value['velocity'])
        with self.lock:
            if sequence <= self.sequence:
                raise ValueError('Velocity commands must not be replayed')
            self.latest, self.sequence = (velocity, float(token)), sequence

    def current(self, now):
        with self.lock:
            if self.latest is None or not 0 <= now-self.latest[1] <= COMMAND_TIMEOUT:
                return [0.]*6, False
            return self.latest[0].copy(), True


def execute(config, stop):
    if set(config) != {'execute'} or type(config['execute']) is not bool:
        raise ValueError('Require an explicit boolean execute setting')
    if config['execute']:
        require_realtime()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as lease:
        try:
            lease.bind(WORKER_LOCK)
        except OSError as error:
            raise RuntimeError('Another robot command worker is active') from error
        return run(config['execute'], stop)


def run(execute, stop):
    import rclpy
    from builtin_interfaces.msg import Duration
    from controller_manager_msgs.srv import ListControllers, SwitchController
    from geometry_msgs.msg import PoseStamped, WrenchStamped
    from rcl_interfaces.srv import GetParameters
    from rclpy.duration import Duration as RosDuration
    from rclpy.parameter import parameter_value_to_python
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from tf2_ros import Buffer, TransformException, TransformListener

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('assistware_cartesian_worker')
    buffer = Buffer(node=node)
    listener = TransformListener(buffer, node)
    latest, clients, outputs = {}, {}, {}
    stream = CommandStream()
    fault, active, started, integrator = [], False, False, None
    last_feedback = 0.
    target_scale = 1.

    def emit(state, message, measured=None):
        value = dict(state=state, message=message, active=active)
        if measured is not None:
            value.update(token=time.monotonic(), frame_id=BASE, measured=measured,
                         target=integrator.position+integrator.quaternion,
                         tracking_error=list(pose_error(integrator.position, integrator.quaternion,
                                                       measured[:3], measured[3:])),
                         target_scale=target_scale)
        try:
            print(json.dumps(value, allow_nan=False), flush=True)
        except BrokenPipeError:
            stop.set()

    def terminal(state, message):
        # Paired final readbacks include settling during controller deactivation.
        try:
            pose, _ = measured() if integrator is not None else (None, None)
        except (RuntimeError, TransformException, ValueError):
            pose = None
        emit(state, message, pose)

    def read_commands():
        try:
            pending = b''
            while not stop.is_set():
                chunk = os.read(sys.stdin.fileno(), 4096)
                if not chunk:
                    break
                pending += chunk
                if len(pending) > 4096:
                    raise ValueError('Oversized velocity command')
                while b'\n' in pending:
                    line, pending = pending.split(b'\n', 1)
                    stream.receive(line, time.monotonic())
        except (OSError, ValueError, TypeError, KeyError) as error:
            fault.append(str(error))
        finally:
            stop.set()

    def service(kind, name, request, cleanup=False):
        if stop.is_set() and not cleanup:
            raise InterruptedError('Cartesian command canceled')
        if name not in clients:
            clients[name] = node.create_client(kind, name)
        client = clients[name]
        deadline = time.monotonic()+3.
        while not client.wait_for_service(timeout_sec=.05):
            if time.monotonic() >= deadline or (stop.is_set() and not cleanup):
                raise RuntimeError('Service unavailable or stopping: '+name)
        future = client.call_async(request)
        while not future.done():
            if time.monotonic() >= deadline or (stop.is_set() and not cleanup):
                raise RuntimeError('Service response unconfirmed: '+name)
            spin(.01)
        if future.result() is None:
            raise RuntimeError('Empty service response: '+name)
        return future.result()

    def controllers():
        return service(ListControllers, '/clare/controller_manager/list_controllers',
                       ListControllers.Request()).controller

    def parameters():
        result = service(GetParameters, '/clare/'+CONTROLLER+'/get_parameters',
                         GetParameters.Request(names=list(PARAMETERS)))
        return dict(zip(PARAMETERS, map(parameter_value_to_python, result.values)))

    def measured():
        message = latest.get('joints')
        if message is None:
            raise RuntimeError('Waiting for measured arm joints')
        age = (node.get_clock().now().nanoseconds-message.header.stamp.sec*10**9-message.header.stamp.nanosec)/1e9
        if (not -.05 <= age <= .15 or len(set(message.name)) != len(message.name)
                or len(message.position) != len(message.name) or len(message.velocity) != len(message.name)):
            raise RuntimeError('Measured arm feedback is incomplete or stale')
        indices = [list(message.name).index(name) for name in JOINTS]
        q = finite_vector([message.position[i] for i in indices], 7)
        dq = finite_vector([message.velocity[i] for i in indices], 7)
        if any(not low+.01 <= value <= high-.01 for value, low, high in zip(q, LOWER, UPPER)) or max(map(abs, dq)) > .2:
            raise RuntimeError('Measured joint limit or speed bound exceeded')
        tf = buffer.lookup_transform(BASE, TCP, Time())
        age = (node.get_clock().now().nanoseconds-tf.header.stamp.sec*10**9-tf.header.stamp.nanosec)/1e9
        if not -.05 <= age <= .15:
            raise RuntimeError('Measured TCP transform is stale')
        t, q = tf.transform.translation, tf.transform.rotation
        pose = [t.x, t.y, t.z, q.x, q.y, q.z, q.w]
        pose_error(pose[:3], pose[3:], pose[:3], pose[3:])
        return pose, dq

    def spin(timeout=0.):
        """Keep feedback alive during controller handshakes without replaying twists."""
        nonlocal last_feedback
        rclpy.spin_once(node, timeout_sec=timeout)
        now = time.monotonic()
        if integrator is not None and now-last_feedback >= 1/30:
            try:
                pose, _ = measured()
            except (RuntimeError, TransformException):
                return
            detail = ('Cartesian velocity stream; slowing target for measured tracking'
                      if started and target_scale < .999 else 'Cartesian velocity stream')
            emit('running' if started else 'ready', detail, pose)
            last_feedback = now

    def target_echo():
        message = latest.get('target')
        if message is None or message.header.frame_id != BASE:
            raise RuntimeError('Current CRISP pose target feedback is unavailable')
        age = (node.get_clock().now().nanoseconds-message.header.stamp.sec*10**9-message.header.stamp.nanosec)/1e9
        p, q = message.pose.position, message.pose.orientation
        error = pose_error(integrator.position, integrator.quaternion,
                           [p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        if not -.05 <= age <= .15 or error[0] > .005 or error[1] > .03:
            raise RuntimeError('Current CRISP target is stale or differs from this worker')

    def exclusive():
        for topic in ('/clare/target_pose', '/clare/target_joint', '/clare/target_wrench'):
            expected = 1 if execute and outputs else 0
            if node.count_publishers(topic) != expected:
                raise RuntimeError('Another publisher can command CRISP: '+topic)

    def publish():
        if not execute:
            return
        message = PoseStamped()
        message.header.frame_id, message.header.stamp = BASE, node.get_clock().now().to_msg()
        message.pose.position.x, message.pose.position.y, message.pose.position.z = integrator.position
        message.pose.orientation.x, message.pose.orientation.y, message.pose.orientation.z, message.pose.orientation.w = integrator.quaternion
        outputs['pose'].publish(message)

    def deactivate():
        nonlocal active
        if not active:
            return
        request = SwitchController.Request(deactivate_controllers=[CONTROLLER],
                    strictness=SwitchController.Request.STRICT, timeout=Duration(sec=3))
        result = service(SwitchController, '/clare/controller_manager/switch_controller', request, cleanup=True)
        state = service(ListControllers, '/clare/controller_manager/list_controllers',
                        ListControllers.Request(), cleanup=True).controller
        if not result.ok or not any(c.name == CONTROLLER and c.state == 'inactive' for c in state):
            raise RuntimeError('Cartesian controller deactivation unconfirmed; check Desk')
        active = False
        deadline, stable_since = time.monotonic()+3., None
        while time.monotonic() < deadline:
            spin(.01)
            message = latest.get('joints')
            if message is None:
                continue
            age = (node.get_clock().now().nanoseconds-message.header.stamp.sec*10**9-message.header.stamp.nanosec)/1e9
            if not -.05 <= age <= .15 or len(message.velocity) != len(message.name):
                stable_since = None
                continue
            velocity = finite_vector([message.velocity[list(message.name).index(name)] for name in JOINTS], 7)
            if max(map(abs, velocity)) <= .01:
                stable_since = time.monotonic() if stable_since is None else stable_since
                if time.monotonic()-stable_since >= .2:
                    return
            else:
                stable_since = None
        raise RuntimeError('Cartesian controller inactive but stationary feedback is unconfirmed; check Desk')

    node.create_subscription(JointState, '/clare/joint_state_broadcaster/joint_states',
                             lambda msg: latest.__setitem__('joints', msg),
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(PoseStamped, '/clare/target_pose',
                             lambda msg: latest.__setitem__('target', msg), 1)
    try:
        target = check_controller(controllers(), parameters())
        if target.state != 'inactive':
            raise RuntimeError('Cartesian controller must be inactive before starting this bridge')
        description = service(GetParameters, '/clare/robot_state_publisher/get_parameters',
                              GetParameters.Request(names=['robot_description']))
        check_description(parameter_value_to_python(description.values[0]))
        deadline = time.monotonic()+5.
        while True:
            spin(.01)
            try:
                pose, dq = measured()
                break
            except (RuntimeError, TransformException):
                if stop.is_set() or time.monotonic() >= deadline:
                    raise RuntimeError('Fresh measured joints and base-to-TCP TF are required')
        integrator = PoseIntegrator(pose[:3], pose[3:])
        exclusive()
        if execute:
            outputs = {'pose': node.create_publisher(PoseStamped, '/clare/target_pose', 1),
                       'joint': node.create_publisher(JointState, '/clare/target_joint', 1),
                       'wrench': node.create_publisher(WrenchStamped, '/clare/target_wrench', 1)}
        threading.Thread(target=read_commands, daemon=True).start()
        previous, stopping = time.monotonic(), False
        emit('ready', 'Cartesian velocity ready' if execute else 'Dry run: target preview only', pose)
        while rclpy.ok():
            for _ in range(8):
                spin()
            time.sleep(.001)
            now = time.monotonic()
            dt = now-previous
            if dt < .01:
                continue
            if dt > MAX_DT:
                raise RuntimeError('Cartesian target update stalled')
            previous = now
            pose, dq = measured()
            exclusive()
            velocity, fresh = stream.current(now)
            if not started:
                if stop.is_set():
                    break
                integrator = PoseIntegrator(pose[:3], pose[3:])
                if any(velocity) and fresh:
                    if max(map(abs, dq)) > .02:
                        raise RuntimeError('Arm must be stationary before Cartesian commands')
                    if execute:
                        for _ in range(10):
                            if stop.is_set():
                                raise InterruptedError('Cartesian command canceled before activation')
                            publish()
                            outputs['joint'].publish(JointState(name=list(JOINTS),
                                position=[latest['joints'].position[list(latest['joints'].name).index(n)] for n in JOINTS],
                                velocity=[0.]*7))
                            outputs['wrench'].publish(WrenchStamped())
                            spin(.01)
                        for publisher in outputs.values():
                            deadline = time.monotonic()+1.
                            while not publisher.wait_for_all_acked(timeout=RosDuration(seconds=.05)):
                                spin()
                                if stop.is_set() or time.monotonic() >= deadline:
                                    raise RuntimeError('Cartesian seed delivery was not acknowledged')
                        exclusive()
                        current, dq = measured()
                        if max(map(abs, dq)) > .02 or any(e > limit for e, limit in zip(
                                pose_error(pose[:3], pose[3:], current[:3], current[3:]), (.002, .02))):
                            raise RuntimeError('Arm moved while preparing Cartesian control')
                        velocity, fresh = stream.current(time.monotonic())
                        if not fresh or not any(velocity) or stop.is_set():
                            raise InterruptedError('Velocity stopped or expired before controller activation')
                        active = True  # A lost activation reply must still trigger cleanup.
                        request = SwitchController.Request(activate_controllers=[CONTROLLER],
                            strictness=SwitchController.Request.STRICT, activate_asap=True, timeout=Duration(sec=3))
                        if not service(SwitchController, '/clare/controller_manager/switch_controller', request).ok:
                            raise RuntimeError('Cartesian controller activation unconfirmed')
                        if check_controller(controllers(), parameters()).state != 'active':
                            raise RuntimeError('Cartesian controller is not active')
                    started = True
                    previous = time.monotonic()
                    continue  # Require another fresh sample after activation; never integrate a service wait.
            else:
                if execute:
                    target_echo()
                error = pose_error(integrator.position, integrator.quaternion, pose[:3], pose[3:])
                if execute and any(e > limit for e, limit in zip(error, TRACKING_LIMITS)):
                    raise RuntimeError('Measured Cartesian tracking error exceeded the bound: '
                        f'translation {error[0]*1000:.2f} mm (limit {TRACKING_LIMITS[0]*1000:.0f} mm), '
                        f'rotation {math.degrees(error[1]):.2f} deg '
                        f'(limit {math.degrees(TRACKING_LIMITS[1]):.2f} deg)')
                stopping |= stop.is_set() or not fresh
                # Reserve braking distance before the hard guard; lag never accumulates
                # as queued motion to replay when the measured robot catches up.
                target_scale = tracking_scale(error, integrator.velocity, velocity) if execute else 1.
                if stopping:
                    target_scale = 0.
                integrator.step([v*target_scale for v in velocity], dt)
                publish()
                if stopping and max(map(abs, integrator.velocity)) < 1e-9:
                    break
        deactivate()
        if fault:
            raise RuntimeError(fault[0])
        terminal('stopped', 'Stopped; request readiness to prepare the next velocity session')
        return 0
    except BaseException as error:
        detail = str(error)
        try:
            deactivate()
        except Exception as cleanup:
            detail += '; '+str(cleanup)
        terminal('failed', detail)
        return 1
    finally:
        stop.set()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    try:
        return execute(json.loads(sys.argv[1]), stop)
    except Exception as error:
        print(json.dumps(dict(state='failed', message=str(error), active=False)), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
