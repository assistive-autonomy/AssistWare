#!/usr/bin/env python3
"""Forward one validated joint target to CookED; never replay a failed command."""
from collections import deque
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import signal
import socket
import subprocess
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from remote_control import JOINTS, validate


FINGERS = ('clare_fr3_finger_joint1', 'clare_fr3_finger_joint2')


def acquire_domain_lock():
    exclusive = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        exclusive.bind('\0assistware.fr3_control.domain.'+os.environ.get('ROS_DOMAIN_ID', '0'))
    except OSError as error:
        exclusive.close()
        raise RuntimeError('A control bridge is already running in this ROS domain; stop it first') from error
    return exclusive


def trajectory_command(message, now_ns):
    stamp = message.header.stamp
    if stamp.sec < 0 or not 0 <= stamp.nanosec < 10**9:
        raise ValueError('Invalid command timestamp')
    captured = stamp.sec*10**9+stamp.nanosec
    if captured and not -.05 <= (now_ns-captured)/1e9 <= 1.:
        raise ValueError('Command is stale or scheduled in the future')
    names = list(message.joint_names)
    if len(message.points) != 1 or len(set(names)) != len(names):
        raise ValueError('Send exactly one named destination; commands are not queued')
    if set(names) not in (set(JOINTS), set(JOINTS+FINGERS)):
        raise ValueError('Require the seven clare_fr3 arm joints, optionally both fingers')
    point = message.points[0]
    if len(point.positions) != len(names):
        raise ValueError('Positions must match the joint names')
    values = dict(zip(names, point.positions))
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError('All targets must be finite')
    for derivative in (point.velocities, point.accelerations):
        if derivative and (len(derivative) != len(names) or any(value != 0. for value in derivative)):
            raise ValueError('Only rest-to-rest targets with zero endpoint derivatives are supported')
    if point.effort:
        raise ValueError('Torque commands are not supported')
    duration = point.time_from_start
    if duration.sec < 0 or not 0 <= duration.nanosec < 10**9:
        raise ValueError('Invalid move duration')
    hand = None
    if set(FINGERS).issubset(values):
        pair = [values[name] for name in FINGERS]
        if all(abs(value-.04) < 1e-9 for value in pair):
            hand = 'open'
        elif all(abs(value) < 1e-9 for value in pair):
            hand = 'close'
        else:
            raise ValueError('Finger targets must be .04/.04 (open) or 0/0 (close)')
    return dict(id=f'{stamp.sec}:{stamp.nanosec}' if captured else f'0:{now_ns}',
                names=list(JOINTS), positions=[values[name] for name in JOINTS],
                duration=duration.sec+duration.nanosec/1e9, gripper=hand)


def ssh_command(host, container, command, worker='remote_control.py', helpers=()):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', host):
        raise ValueError('Invalid SSH host')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', container):
        raise ValueError('Invalid container name')
    if worker not in ('remote_control.py', 'remote_twist_control.py') or any(
            name not in ('remote_control', 'cartesian_velocity') for name in helpers):
        raise ValueError('Unknown robot command worker')
    helper = ''
    if helpers:
        helper = 'import sys, types\n'
        for name in helpers:
            source = Path(__file__).with_name(name+'.py').read_text()
            helper += (f'_module = types.ModuleType({name!r})\n'
                       f'sys.modules[{name!r}] = _module\n'
                       f'exec({source!r}, _module.__dict__)\n')
    helper += Path(__file__).with_name(worker).read_text()
    remote = 'source /opt/ros/humble/setup.bash; exec '+shlex.join([
        'env', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp',
        'python3', '-u', '-c', helper, json.dumps(command, allow_nan=False)])
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=3', '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2',
            '--', host, shlex.join(['docker', 'exec', '-i', container, 'bash', '-lc', remote])]


class ControlBridge(Node):
    def __init__(self):
        super().__init__('fr3_control')
        self.execute = self.declare_parameter('execute', False).value
        self.host = self.declare_parameter('remote_host', 'robot@192.168.106.24').value
        self.container = self.declare_parameter('container', 'cooked_deploy').value
        self.feedback = None
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.cancel = threading.Event()
        self.busy, self.process, self.worker = False, None, None
        self.fault = None
        self.seen = deque(maxlen=64)
        self.status = self.create_publisher(String, '/fr3_hardware/status', 10)
        self.create_subscription(JointState, '/hardware_bringup/robot_joint_states',
                                 self.receive_state, qos_profile_sensor_data)
        self.create_subscription(JointTrajectory, '/fr3_hardware/joint_trajectory', self.receive_target, 1)
        self.create_service(Trigger, '/fr3_hardware/ready', self.ready)
        self.create_service(Trigger, '/fr3_hardware/cancel', self.cancel_command)
        self.get_logger().info('Execution enabled; waiting for explicit targets.' if self.execute
                               else 'DRY RUN: validating targets; no NUC commands will be sent.')

    def receive_state(self, message):
        names = list(message.name)
        if (len(set(names)) != len(names) or not set(JOINTS).issubset(names)
                or len(message.position) != len(names) or len(message.velocity) != len(names)):
            self.feedback = None
            return
        indices = [names.index(name) for name in JOINTS]
        q = [message.position[i] for i in indices]
        dq = [message.velocity[i] for i in indices]
        if all(math.isfinite(value) for value in q+dq):
            stamp = message.header.stamp
            self.feedback = q, dq, stamp.sec*10**9+stamp.nanosec, time.monotonic()
        else:
            self.feedback = None

    def snapshot(self):
        if self.feedback is None:
            raise ValueError('No valid arm position/velocity feedback on /hardware_bringup/robot_joint_states. '
                             'Keep NUC bringup running and start hardware_bringup with robot_state:=true, '
                             'or run: ros2 run hardware_bringup robot_state_relay.py')
        q, dq, stamp, received = self.feedback
        age = (self.get_clock().now().nanoseconds-stamp)/1e9
        if age < -.05 or max(age, time.monotonic()-received) > .5:
            raise ValueError('Measured arm feedback is stale')
        return q, dq, max(age, time.monotonic()-received)

    def ready(self, request, response):
        try:
            self.snapshot()
            if self.busy or self.stop.is_set():
                raise ValueError('A command is running or the bridge is stopping')
            if self.fault:
                raise ValueError(self.fault+'; inspect the robot before restarting the bridge')
            response.success = True
            response.message = 'Execution enabled' if self.execute else 'Dry run: execution disabled'
        except ValueError as error:
            response.message = str(error)
        return response

    def report(self, identifier, status, message):
        self.status.publish(String(data=json.dumps(dict(id=identifier, status=status, message=message))))
        self.get_logger().info(f'{identifier} {status}: {message}')

    def cancel_command(self, request, response):
        with self.lock:
            response.success = self.busy
            if self.busy:
                self.cancel.set()
        response.message = 'Cancellation requested; wait for command result' if response.success else 'No command is running'
        return response

    def receive_target(self, message):
        identifier = f'{message.header.stamp.sec}:{message.header.stamp.nanosec}'
        try:
            payload = trajectory_command(message, self.get_clock().now().nanoseconds)
            identifier = payload['id']
            with self.lock:
                if self.busy or self.stop.is_set():
                    raise ValueError('Bridge is busy; the new target was not queued')
                if self.fault:
                    raise ValueError(self.fault+'; inspect the robot before restarting the bridge')
                if identifier in self.seen:
                    raise ValueError('Duplicate command; targets are never replayed')
                payload = validate(payload, *self.snapshot())
                self.seen.append(identifier)
                self.cancel.clear()
                self.busy = True
            self.report(identifier, 'accepted', 'Target validated')
            if not self.execute:
                self.report(identifier, 'dry_run', 'Validated only; no controller or gripper command sent')
                self.busy = False
                return
            self.worker = threading.Thread(target=self.forward, args=(payload,), daemon=True)
            self.worker.start()
        except (ValueError, TypeError, OverflowError) as error:
            self.report(identifier, 'rejected', str(error))

    def forward(self, payload):
        process, finished, cancellation_requested = None, False, False
        success_message = None
        try:
            if self.stop.is_set() or self.cancel.is_set():
                self.report(payload['id'], 'canceled', 'Canceled before dispatch')
                return
            process = subprocess.Popen(ssh_command(self.host, self.container, payload),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            with self.lock:
                self.process = process
            deadline, buffer = time.monotonic()+payload['duration']+90., b''
            while time.monotonic() < deadline:
                if (self.stop.is_set() or self.cancel.is_set()) and not cancellation_requested:
                    process.stdin.close()
                    cancellation_requested = True
                    deadline = time.monotonic()+30.
                if not select.select([process.stdout], [], [], .1)[0]:
                    continue
                chunk = os.read(process.stdout.fileno(), 4096)
                if not chunk:
                    break
                buffer += chunk
                if len(buffer) > 65536:
                    raise ValueError('Unexpectedly large remote response')
                while b'\n' in buffer:
                    line, buffer = buffer.split(b'\n', 1)
                    try:
                        status = json.loads(line)
                        if status['id'] != payload['id'] or status['status'] not in (
                                'running', 'succeeded', 'failed', 'canceled'):
                            continue
                        if status['status'] == 'succeeded':
                            success_message = str(status['message'])
                        else:
                            self.report(payload['id'], status['status'], str(status['message']))
                        finished = status['status'] in ('succeeded', 'failed', 'canceled')
                        if status['status'] == 'failed':
                            self.fault = str(status['message'])
                    except (ValueError, KeyError, TypeError):
                        continue
                    if finished:
                        break
                if finished:
                    break
            if not finished:
                self.fault = 'Remote command completion was not confirmed'
                self.report(payload['id'], 'failed',
                            'Connection ended or timed out; cancellation requested; check measured robot state')
        except (OSError, ValueError) as error:
            self.fault = str(error)
            self.report(payload['id'], 'failed', str(error))
        finally:
            if process is not None:
                if process.stdin:
                    process.stdin.close()  # EOF cancels only this command's owned remote goal.
                try:
                    remaining = max(.1, deadline-time.monotonic()) if cancellation_requested else (8. if finished else 30.)
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=2.)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            with self.lock:
                self.process, self.busy = None, False
                # Success allows the caller to submit its next command immediately.
                if success_message is not None:
                    self.report(payload['id'], 'succeeded', success_message)

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=35.)


def main():
    from rclpy.signals import SignalHandlerOptions
    exclusive = acquire_domain_lock()
    try:
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = ControlBridge()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: node.stop.set())
        try:
            while rclpy.ok() and not node.stop.is_set():
                rclpy.spin_once(node, timeout_sec=.1)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.close()
            node.destroy_node()
            rclpy.try_shutdown()
    finally:
        exclusive.close()


if __name__ == '__main__':
    main()
