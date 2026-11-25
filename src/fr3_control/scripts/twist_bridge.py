#!/usr/bin/env python3
"""Fresh PC twists over reusable SSH sessions; pose integration stays on the NUC."""
import json
import math
import os
import select
import signal
import subprocess
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from cartesian_velocity import finite_vector, validate_velocity
from control_bridge import acquire_domain_lock, ssh_command


FRESHNESS = .2
STARTUP_TIMEOUT = 25.
STOP_TIMEOUT = 12.


def twist_command(message, now_ns, frame, token, feedback_age):
    stamp = message.header.stamp
    captured = stamp.sec*10**9+stamp.nanosec
    if (not 0 <= stamp.sec < 2**31 or not 0 <= stamp.nanosec < 10**9 or captured == 0
            or not -.05 <= (now_ns-captured)/1e9 <= FRESHNESS):
        raise ValueError('Twist requires a fresh nonzero timestamp')
    if not frame or message.header.frame_id != frame:
        raise ValueError('Twist frame must match the measured robot base frame: '+str(frame))
    if (type(token) not in (int, float) or not math.isfinite(token) or token < 0
            or not 0 <= feedback_age <= FRESHNESS):
        raise ValueError('Fresh remote pose feedback is required')
    twist = message.twist
    velocity = validate_velocity([twist.linear.x, twist.linear.y, twist.linear.z,
                                  twist.angular.x, twist.angular.y, twist.angular.z])
    return dict(velocity=velocity, frame_id=frame, token=float(token))


def pose_values(values):
    values = finite_vector(values, 7)
    length = math.sqrt(sum(value*value for value in values[3:]))
    if abs(length-1.) > .001:
        raise ValueError('Remote pose quaternion must have unit norm')
    return values[:3]+[value/length for value in values[3:]]


class TwistBridge(Node):
    def __init__(self, **kwargs):
        super().__init__('fr3_twist_control', **kwargs)
        self.execute = self.declare_parameter('execute', False).value
        self.host = self.declare_parameter('remote_host', 'robot@192.168.106.24').value
        self.container = self.declare_parameter('container', 'cooked_deploy').value
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.session_stop, self.rearm = threading.Event(), threading.Event()
        self.session_finished = threading.Event()
        self.phase, self.not_before = 'starting', 0
        self.pending = self.process = self.feedback = None
        self.fault = None
        self.sequence, self.last_stamp = 0, 0
        self.terminal_received = False
        self.status = self.create_publisher(String, '/fr3_hardware/twist_status', 10)
        self.target = self.create_publisher(PoseStamped, '/fr3_hardware/target_pose', 1)
        self.measured = self.create_publisher(PoseStamped, '/fr3_hardware/tcp_pose', 1)
        self.create_subscription(TwistStamped, '/fr3_hardware/twist', self.receive_twist, 1)
        self.create_service(Trigger, '/fr3_hardware/twist_ready', self.ready)
        self.create_service(Trigger, '/fr3_hardware/twist_stop', self.request_stop)
        self.create_service(Trigger, '/fr3_hardware/twist_reset', self.reset)
        self.worker = threading.Thread(target=self.forward, name='fr3-twist-ssh', daemon=True)
        self.worker.start()

    def report(self, state, message):
        self.status.publish(String(data=json.dumps(dict(state=state, message=message))))

    def fail(self, message):
        with self.lock:
            previous = self.fault
            if not self.fault:
                self.fault = message
            elif message not in self.fault:
                self.fault += '; '+message
            self.pending = None
            self.phase = 'fault'
            detail = self.fault
            self.session_stop.set()
        if detail != previous:
            self.get_logger().error(detail)
        self.report('failed', detail)

    def reset(self, request, response):
        with self.lock:
            if self.stop.is_set() or not self.fault or not self.session_finished.is_set():
                response.success = False
                response.message = 'Reset requires a fault and a finished remote session'
            else:
                self.fault = self.feedback = self.pending = None
                self.phase = 'idle'
                response.success = True
                response.message = 'Fault acknowledged; the next readiness request checks the robot'
        return response

    def ready(self, request, response):
        with self.lock:
            fresh = self.feedback and time.monotonic()-self.feedback[2] <= FRESHNESS
            response.success = bool(fresh and self.phase == 'ready'
                                    and not self.fault and not self.stop.is_set())
            if self.fault:
                response.message = ('Fault: '+self.fault+
                    '. Inspect the robot, then call /fr3_hardware/twist_reset')
            elif self.stop.is_set():
                response.message = 'Bridge is shutting down'
            elif self.phase == 'idle':
                self.phase = 'starting'
                self.session_stop.clear()
                self.rearm.set()
                response.message = 'Preparing a new velocity session; wait for readiness'
            elif response.success:
                response.message = 'Execution enabled' if self.execute else 'Dry run: execution disabled'
            elif self.phase in ('running', 'stopping'):
                response.message = 'A velocity session is running or stopping; wait for confirmed stop'
            else:
                response.message = 'Waiting for fresh measured robot pose'
        return response

    def request_stop(self, request, response):
        with self.lock:
            self.pending = None
            if self.fault or self.stop.is_set():
                response.success = False
                response.message = self.fault or 'Bridge is stopping'
                return response
            if self.phase == 'idle':
                response.success = True
                response.message = 'Already stopped'
                return response
            self.phase = 'stopping'
            self.session_stop.set()
        response.success = True
        response.message = 'Stop requested; wait for confirmed stop before another velocity session'
        return response

    def receive_twist(self, message):
        try:
            with self.lock:
                if (self.fault or self.stop.is_set() or self.session_stop.is_set()
                        or self.phase not in ('ready', 'running')):
                    self.pending = None
                    return  # Late packets must not overwrite a confirmed stopped/fault status.
                frame, token, received = self.feedback or ('', None, -math.inf)
                now = time.monotonic()
                command = twist_command(message, self.get_clock().now().nanoseconds,
                                        frame, token, now-received)
                stamp = message.header.stamp.sec*10**9+message.header.stamp.nanosec
                if stamp <= self.not_before:
                    raise ValueError('Twist predates the current velocity session')
                if stamp <= self.last_stamp:
                    raise ValueError('Duplicate or out-of-order Twist timestamp')
                self.last_stamp = stamp
                self.sequence += 1
                command['seq'] = self.sequence
                self.pending = (command, now, stamp)
        except (ValueError, TypeError, OverflowError) as error:
            with self.lock:
                self.pending = None
            self.report('rejected', str(error))

    def receive_packet(self, packet):
        state, message = packet['state'], packet['message']
        if state not in ('ready', 'running', 'stopped', 'failed') or not isinstance(message, str):
            raise ValueError('Invalid remote status')
        if state in ('stopped', 'failed'):
            if state == 'stopped' and packet.get('active') is not False:
                raise ValueError('Remote stop did not confirm an inactive controller')
            self.terminal_received = True
            if state == 'failed':
                self.fail(message)
            else:
                with self.lock:
                    self.pending = None
                    if self.fault:
                        return
                    self.phase = 'stopping'
                self.status.publish(String(data=json.dumps(packet, allow_nan=False)))
            return
        if all(key in packet for key in ('frame_id', 'token', 'measured', 'target', 'active')):
            frame, token = packet['frame_id'], packet['token']
            if (not isinstance(frame, str) or not frame or type(token) not in (int, float)
                    or not math.isfinite(token) or token < 0 or type(packet['active']) is not bool):
                raise ValueError('Invalid remote pose metadata')
            poses = (pose_values(packet['measured']), pose_values(packet['target']))
            receipt = self.get_clock().now().to_msg()
            with self.lock:
                if self.feedback and (frame != self.feedback[0] or token <= self.feedback[1]):
                    raise ValueError('Remote frame changed or feedback token went backwards')
                self.feedback = frame, float(token), time.monotonic()
                if self.phase == 'starting':
                    self.not_before = receipt.sec*10**9+receipt.nanosec
                if (not self.session_stop.is_set() and not self.stop.is_set()
                        and not self.fault and self.phase != 'stopping'):
                    self.phase = 'running' if state == 'running' or packet['active'] else 'ready'
            for publisher, values in zip((self.measured, self.target), poses):
                pose = PoseStamped()
                pose.header.frame_id, pose.header.stamp = frame, receipt
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = values[:3]
                pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = values[3:]
                publisher.publish(pose)
        if not self.fault:
            self.status.publish(String(data=json.dumps(packet, allow_nan=False)))

    def take_command(self):
        with self.lock:
            pending, self.pending = self.pending, None
            if (pending is None or self.stop.is_set() or self.session_stop.is_set()
                    or self.phase not in ('ready', 'running')):
                return None
            command, received, stamp = pending
            age = (self.get_clock().now().nanoseconds-stamp)/1e9
            if (time.monotonic()-received > FRESHNESS or not -.05 <= age <= FRESHNESS
                    or not self.feedback or time.monotonic()-self.feedback[2] > FRESHNESS):
                return None
        return (json.dumps(command, allow_nan=False)+'\n').encode()

    def forward(self):
        while not self.stop.is_set():
            clean = self.run_session()
            with self.lock:
                self.phase = 'idle' if clean else 'fault'
                self.pending = self.feedback = None
                self.session_finished.set()
            # A fault additionally requires an explicit reset before ready can rearm.
            while not self.stop.is_set() and not self.rearm.wait(.05):
                pass
            if self.stop.is_set():
                break
            self.rearm.clear()
            with self.lock:
                self.session_finished.clear()
                self.phase = 'stopping' if self.session_stop.is_set() else 'starting'
                self.pending, self.feedback = None, None
                self.terminal_received = False
            self.report('starting', 'Preparing a new velocity session')

    def run_session(self):
        process, deadline, buffer = None, None, b''
        exit_code = None
        started = time.monotonic()
        try:
            process = subprocess.Popen(ssh_command(self.host, self.container, {'execute': self.execute},
                worker='remote_twist_control.py', helpers=('remote_control', 'cartesian_velocity')),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True)
            self.process = process
            os.set_blocking(process.stdin.fileno(), False)
            while not self.terminal_received:
                if (self.stop.is_set() or self.session_stop.is_set()) and deadline is None:
                    process.stdin.close()
                    deadline = time.monotonic()+STOP_TIMEOUT
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f'Remote stop was not confirmed within {STOP_TIMEOUT:g} seconds')
                if deadline is None:
                    with self.lock:
                        feedback, pending = self.feedback, self.pending is not None
                    if ((feedback is None and time.monotonic()-started > STARTUP_TIMEOUT)
                            or (feedback and time.monotonic()-feedback[2] > .5)):
                        self.fail('Remote pose feedback is missing or stale')
                        continue
                else:
                    pending = False
                readers, writers, _ = select.select([process.stdout], [process.stdin] if pending else [], [], .02)
                if readers:
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    buffer += chunk
                    if len(buffer) > 65536:
                        raise ValueError('Unexpectedly large remote response')
                    while b'\n' in buffer:
                        line, buffer = buffer.split(b'\n', 1)
                        try:
                            packet = json.loads(line)
                        except (ValueError, UnicodeError):
                            continue  # ROS/SSH startup logs are not data packets.
                        self.receive_packet(packet)
                        if self.terminal_received:
                            break
                if writers and not self.stop.is_set() and not self.session_stop.is_set() and not self.terminal_received:
                    command = self.take_command()
                    if command is not None:
                        try:
                            written = os.write(process.stdin.fileno(), command)
                        except BlockingIOError:
                            continue  # Drop rather than queue/retry a velocity sample.
                        if written != len(command):
                            raise ValueError('Incomplete velocity write; stopping remote worker')
        except (OSError, ValueError, TypeError, KeyError, TimeoutError) as error:
            self.fail(str(error))
        finally:
            if process is not None:
                if not process.stdin.closed:
                    process.stdin.close()
                try:
                    remaining = max(.1, deadline-time.monotonic()) if deadline is not None else STOP_TIMEOUT
                    exit_code = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=1.)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=1.)
                process.stdout.close()
                self.process = None
            if not self.terminal_received:
                self.fail('Remote stream ended without confirmed stop')
            elif exit_code != 0 and not self.fault:
                self.fail('Remote worker exit was not clean')
        return self.terminal_received and exit_code == 0 and not self.fault

    def close(self):
        self.stop.set()
        self.rearm.set()
        self.worker.join(timeout=16.)


def main():
    from rclpy.signals import SignalHandlerOptions

    exclusive = acquire_domain_lock()
    try:
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = TwistBridge()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: node.stop.set())
        try:
            while rclpy.ok() and not node.stop.is_set():
                rclpy.spin_once(node, timeout_sec=.05)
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
