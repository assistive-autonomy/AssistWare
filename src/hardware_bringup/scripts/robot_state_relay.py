#!/usr/bin/env python3
"""Read CookED JointState over SSH; publish locally without robot commands."""
import json
import math
import re
import shlex
import subprocess
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState


# Executed in RAM inside the existing container: no files, services or actions.
REMOTE_READER = r'''
import json, math, sys, threading, time
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
rclpy.init()
node = rclpy.create_node('assistware_joint_state_reader')
pending = gripper = None
def receive(message):
    global pending
    pending = message
def receive_gripper(message):
    global gripper
    gripper = message
def measured_state(message, gripper, now):
    # CookED's aggregate can contain zero defaults: use the Hand's measured state.
    fingers = ('fr3_finger_joint1', 'fr3_finger_joint2')
    prefixes = [name[:-len('fr3_joint1')] for name in message.name if name.endswith('fr3_joint1')]
    keep = [i for i, name in enumerate(message.name) if not any(name.endswith(finger) for finger in fingers)]
    data = dict(frame_id=message.header.frame_id, name=[message.name[i] for i in keep])
    for key in ('position', 'velocity', 'effort'):
        values = getattr(message, key)
        data[key] = [values[i] for i in keep] if len(values) == len(message.name) else []
    if gripper is None or len(prefixes) != 1:
        return data
    age = (now-gripper.header.stamp.sec*10**9-gripper.header.stamp.nanosec)/1e9
    if not -.05 <= age <= .5 or len(gripper.position) != len(gripper.name):
        return data
    indices = []
    for finger in fingers:
        matches = [i for i, name in enumerate(gripper.name) if name in (finger, prefixes[0]+finger)]
        if len(matches) != 1:
            return data
        indices.append(matches[0])
    if any(not math.isfinite(gripper.position[i]) for i in indices):
        return data
    data['capture_age'] = age
    data['name'].extend(prefixes[0]+finger for finger in fingers)
    for key in ('position', 'velocity', 'effort'):
        values = getattr(gripper, key)
        if len(values) == len(gripper.name) and all(math.isfinite(values[i]) for i in indices) and data[key]:
            data[key].extend(values[i] for i in indices)
        else:
            data[key] = []
    return data
def emit():
    global pending
    message, pending = pending, None
    if message is None:
        return
    now = node.get_clock().now().nanoseconds
    age = (now-message.header.stamp.sec*10**9-message.header.stamp.nanosec)/1e9
    if not -.05 <= age <= .5:
        return
    data = measured_state(message, gripper, now)
    data.update(stamp=[message.header.stamp.sec, message.header.stamp.nanosec],
        sent_monotonic=time.monotonic(), capture_age=max(age, data.get('capture_age', age)))
    print(json.dumps(data, allow_nan=False), flush=True)
def disconnected():
    sys.stdin.buffer.read()
    rclpy.try_shutdown()
node.create_subscription(JointState, sys.argv[1], receive,
    QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
node.create_subscription(JointState, sys.argv[1].rsplit('/', 1)[0]+'/franka_gripper/joint_states',
    receive_gripper, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
node.create_timer(1/30, emit)
threading.Thread(target=disconnected, daemon=True).start()
try:
    rclpy.spin(node)
except (KeyboardInterrupt, ExternalShutdownException, BrokenPipeError):
    pass
finally:
    node.destroy_node()
    rclpy.try_shutdown()
'''


def ssh_command(host, container, topic):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', host):
        raise ValueError('Use an SSH host or user@host without command options')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', container):
        raise ValueError('Invalid container name')
    if not re.fullmatch(r'/[A-Za-z_][A-Za-z0-9_/]*', topic):
        raise ValueError('Use an absolute ROS joint-state topic')
    reader = 'source /opt/ros/humble/setup.bash; exec '+shlex.join(
        ['env', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp', 'python3', '-u', '-c', REMOTE_READER, topic])
    remote = shlex.join(['docker', 'exec', '-i', container, 'bash', '-lc', reader])
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=3', '-o', 'ServerAliveInterval=2',
            '-o', 'ServerAliveCountMax=2', '--', host, remote]


class StreamClock:
    """Reject excess transport delay without synchronising the machines' clocks."""
    def __init__(self):
        self.offset = None

    def check(self, sent, capture_age, received):
        if (any(type(value) not in (int, float) or not math.isfinite(value)
                for value in (sent, capture_age, received))
                or sent < 0 or not -.05 <= capture_age <= .5):
            raise ValueError('Invalid joint-state transport timing')
        offset = received-sent
        self.offset = offset if self.offset is None else min(self.offset, offset)
        if max(0., capture_age)+offset-self.offset > .5:
            raise ValueError('Joint-state packet was buffered in transit')


def decode_state(line, receipt_stamp, *, clock=None, received=None):
    if len(line) > 65536:
        raise ValueError('Unexpectedly large joint-state packet')
    data = json.loads(line)
    names, positions, stamp = data['name'], data['position'], data['stamp']
    if (not isinstance(names, list) or not 1 <= len(names) <= 32
            or any(not isinstance(name, str) or not name or len(name) > 128 for name in names)
            or len(set(names)) != len(names) or len(positions) != len(names)
            or len(stamp) != 2 or any(type(value) is not int for value in stamp)
            or not 0 <= stamp[0] < 2**31 or not 0 <= stamp[1] < 10**9):
        raise ValueError('Malformed joint names, positions or capture stamp')
    message = JointState()
    message.header.frame_id = data.get('frame_id', '')
    message.header.stamp = receipt_stamp  # NUC and workstation clocks need not match.
    message.name = names
    for key in ('position', 'velocity', 'effort'):
        values = data[key]
        if (not isinstance(values, list) or len(values) not in (0, len(names))
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
            raise ValueError('Joint vectors must be finite and match the name vector')
        setattr(message, key, list(map(float, values)))
    if clock is not None:
        clock.check(data['sent_monotonic'], data['capture_age'], received)
    return message, tuple(stamp)


class RobotStateRelay(Node):
    def __init__(self):
        super().__init__('robot_state_relay')
        defaults = dict(remote_host='robot@192.168.106.24', container='cooked_deploy',
                        remote_topic='/clare/joint_states', output_topic='/hardware_bringup/robot_joint_states')
        values = {key: self.declare_parameter(key, value).value for key, value in defaults.items()}
        self.command = ssh_command(values['remote_host'], values['container'], values['remote_topic'])
        self.publisher = self.create_publisher(JointState, values['output_topic'], 1)
        self.stop, self.lock = threading.Event(), threading.Lock()
        self.process_lock = threading.Lock()
        self.latest, self.process, self.last_warning = None, None, 0.
        self.worker = threading.Thread(target=self._read, daemon=True)
        self.worker.start()
        self.create_timer(1/30, self._publish)
        self.get_logger().info(f"Read-only joint relay: {values['remote_host']} {values['remote_topic']}")

    def _read(self):
        while not self.stop.is_set():
            process = None
            try:
                process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT)
                self.process = process
                previous, clock = None, StreamClock()
                while not self.stop.is_set():
                    line = process.stdout.readline(65537)
                    if not line:
                        break
                    try:
                        received = time.monotonic()
                        message, stamp = decode_state(line, self.get_clock().now().to_msg(),
                                                      clock=clock, received=received)
                        if previous is not None and stamp <= previous:
                            continue
                        previous = stamp
                        with self.lock:
                            self.latest = message, received
                    except (ValueError, TypeError, KeyError, OverflowError, AssertionError):
                        continue  # SSH/ROS startup logs are not data packets.
            except OSError as error:
                self.get_logger().warning(str(error))
            finally:
                if process is not None:
                    self._disconnect(process)
                self.process = None
            if not self.stop.is_set() and time.monotonic()-self.last_warning > 5.:
                self.get_logger().warning('Joint-state SSH stream disconnected; retrying. Check NUC bringup and SSH access.')
                self.last_warning = time.monotonic()
            self.stop.wait(2.)

    def _disconnect(self, process):
        with self.process_lock:
            if process.stdin:
                process.stdin.close()  # EOF stops only the remote read-only subscriber.
            try:
                process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def _publish(self):
        with self.lock:
            latest, self.latest = self.latest, None
        if latest is not None and time.monotonic()-latest[1] <= .5:
            self.publisher.publish(latest[0])

    def close(self):
        self.stop.set()
        process = self.process
        if process is not None:
            self._disconnect(process)
        self.worker.join(timeout=4.)


def main():
    rclpy.init()
    node = RobotStateRelay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
