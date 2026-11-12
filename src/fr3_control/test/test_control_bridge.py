"""Exercise the PC command boundary without connecting to, or commanding, hardware."""
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import sys
import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


SCRIPTS = Path(__file__).parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('control_bridge', SCRIPTS/'control_bridge.py')
BRIDGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BRIDGE)
HOME = [0., -.7853981633974483, 0., -2.356194490192345, 0., 1.5707963267948966, .7853981633974483]


def target(hand=None):
    message = JointTrajectory()
    message.header.stamp.sec = 100
    message.joint_names = list(BRIDGE.JOINTS)
    point = JointTrajectoryPoint(positions=HOME, velocities=[0.]*7, accelerations=[0.]*7)
    point.time_from_start.sec = 8
    if hand is not None:
        message.joint_names += list(BRIDGE.FINGERS)
        point.positions.extend([hand]*2)
        point.velocities.extend([0., 0.])
        point.accelerations.extend([0., 0.])
    message.points = [point]
    return message


def bridge():
    node = BRIDGE.ControlBridge.__new__(BRIDGE.ControlBridge)
    node.execute = False
    node.feedback = (HOME, [0.]*7, 100_000_000_000, BRIDGE.time.monotonic())
    node.get_clock = Mock(return_value=SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_100_000_000)))
    node.lock, node.stop = threading.Lock(), threading.Event()
    node.cancel = threading.Event()
    node.busy, node.process, node.worker = False, None, None
    node.fault = None
    node.seen, node.report = deque(maxlen=64), Mock()
    return node


@pytest.mark.parametrize('hand,expected', [(None, None), (.04, 'open'), (0., 'close')])
def test_joint_and_optional_gripper_commands_preserve_names_and_values(hand, expected):
    command = BRIDGE.trajectory_command(target(hand), 100_100_000_000)
    assert command['positions'] == HOME
    assert command['names'] == list(BRIDGE.JOINTS)
    assert command['duration'] == 8.
    assert command['gripper'] == expected
    assert command['id'] == '100:0'


def test_named_joints_are_reordered_without_requiring_wire_order():
    message = target(.04)
    message.joint_names.reverse()
    for key in ('positions', 'velocities', 'accelerations'):
        getattr(message.points[0], key).reverse()
    assert BRIDGE.trajectory_command(message, 100_100_000_000)['positions'] == HOME


@pytest.mark.parametrize('change', [
    lambda m: setattr(m, 'points', []),
    lambda m: m.points.append(m.points[0]),
    lambda m: setattr(m, 'joint_names', ['same']*7),
    lambda m: m.points[0].positions.__setitem__(0, float('nan')),
    lambda m: m.points[0].velocities.__setitem__(0, .1),
    lambda m: setattr(m.points[0], 'effort', [0.]*7),
    lambda m: setattr(m.header.stamp, 'sec', 98),
    lambda m: setattr(m.header.stamp, 'sec', 101),
])
def test_unsupported_or_stale_commands_are_rejected(change):
    message = target()
    change(message)
    with pytest.raises(ValueError):
        BRIDGE.trajectory_command(message, 100_100_000_000)


def test_intermediate_or_asymmetric_finger_commands_are_not_silently_rounded():
    for left, right in ((.02, .02), (.04, 0.)):
        message = target(.04)
        message.points[0].positions = list(message.points[0].positions[:-2])+[left, right]
        with pytest.raises(ValueError, match='Finger'):
            BRIDGE.trajectory_command(message, 100_100_000_000)


def test_default_dry_run_validates_but_never_starts_a_worker_or_ssh(monkeypatch):
    node = bridge()
    popen, worker = Mock(), Mock()
    monkeypatch.setattr(BRIDGE.subprocess, 'Popen', popen)
    monkeypatch.setattr(BRIDGE.threading, 'Thread', worker)
    node.receive_target(target(.04))
    assert [call.args[1] for call in node.report.call_args_list] == ['accepted', 'dry_run']
    assert not node.busy
    popen.assert_not_called()
    worker.assert_not_called()
    # Repeated middleware delivery must never replay a command.
    node.receive_target(target(.04))
    assert node.report.call_args.args[1] == 'rejected'


def test_busy_stale_feedback_and_out_of_limits_targets_never_forward(monkeypatch):
    worker = Mock()
    monkeypatch.setattr(BRIDGE.threading, 'Thread', worker)
    for kind in ('busy', 'stale', 'limits'):
        node, message = bridge(), target()
        node.execute = True
        if kind == 'busy':
            node.busy = True
        elif kind == 'stale':
            node.feedback = (HOME, [0.]*7, 98_000_000_000, BRIDGE.time.monotonic())
        else:
            message.points[0].positions[3] = 0.
        node.receive_target(message)
        assert node.report.call_args.args[1] == 'rejected'
    worker.assert_not_called()


def test_ready_service_has_no_activation_side_effect_and_requires_fresh_feedback():
    node = bridge()
    result = node.ready(Trigger.Request(), Trigger.Response())
    assert result.success and 'disabled' in result.message
    node.feedback = None
    assert not node.ready(Trigger.Request(), Trigger.Response()).success


def test_cancel_requests_only_the_bridge_current_command_without_switching_controllers():
    node = bridge()
    assert not node.cancel_command(Trigger.Request(), Trigger.Response()).success
    assert not node.cancel.is_set()
    node.busy = True
    assert node.cancel_command(Trigger.Request(), Trigger.Response()).success
    assert node.cancel.is_set()


def test_feedback_uses_explicit_arm_names_and_requires_real_velocity_measurements():
    node = bridge()
    message = JointState(name=list(BRIDGE.JOINTS)[::-1], position=HOME[::-1], velocity=[0.]*7)
    message.header.stamp.sec = 100
    node.receive_state(message)
    assert node.snapshot()[0] == HOME
    message.velocity = []
    node.receive_state(message)
    assert node.feedback is None


def test_ssh_quoting_preserves_payload_and_only_executes_the_existing_runtime():
    command = BRIDGE.trajectory_command(target(.04), 100_100_000_000)
    args = BRIDGE.ssh_command('robot@192.168.106.24', 'cooked_deploy', command)
    assert 'BatchMode=yes' in args and 'StrictHostKeyChecking=yes' in args
    docker = shlex.split(args[-1])
    assert docker[:6] == ['docker', 'exec', '-i', 'cooked_deploy', 'bash', '-lc']
    python = shlex.split(docker[-1].split('; exec ', 1)[1])
    assert python[:5] == ['env', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp', 'python3', '-u', '-c']
    assert not any(part.startswith('ROS_DOMAIN_ID=') for part in python[:5])
    assert json.loads(python[-1]) == command
    assert python[-2] == (SCRIPTS/'remote_control.py').read_text()
    with pytest.raises(ValueError):
        BRIDGE.ssh_command('robot@host;bad', 'cooked_deploy', command)


@pytest.mark.parametrize('status', ['succeeded', 'canceled', 'failed'])
def test_owned_ssh_status_cleanup_and_failure_latch_without_a_network(status, monkeypatch):
    node = bridge()
    node.host, node.container, node.busy = 'robot@host', 'cooked_deploy', True
    payload = BRIDGE.trajectory_command(target(), 100_100_000_000)
    reader, writer = os.pipe()
    response = dict(id=payload['id'], status=status, message='Remote action result')
    os.write(writer, (json.dumps(response)+'\n').encode())
    os.close(writer)
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=os.fdopen(reader, 'rb', buffering=0),
                              wait=Mock(return_value=0))
    popen = Mock(return_value=process)
    monkeypatch.setattr(BRIDGE.subprocess, 'Popen', popen)
    node.forward(payload)
    assert popen.call_args.kwargs['start_new_session'] is True
    assert process.stdin.closed and not node.busy and node.process is None
    assert node.report.call_args.args[1] == status
    assert bool(node.fault) == (status == 'failed')
    process.stdout.close()


@pytest.mark.parametrize('hand', [.04, 0.])
def test_success_is_published_only_after_cleanup_and_ready_for_next_command(hand, monkeypatch):
    node = bridge()
    node.host, node.container, node.busy = 'robot@host', 'cooked_deploy', True
    payload = BRIDGE.trajectory_command(target(hand), 100_100_000_000)
    reader, writer = os.pipe()
    response = dict(id=payload['id'], status='succeeded', message='Measured targets reached')
    os.write(writer, (json.dumps(response)+'\n').encode())
    os.close(writer)
    cleaned, reported = [], []
    def wait(timeout):
        assert process.stdin.closed and node.busy
        assert not node.ready(Trigger.Request(), Trigger.Response()).success
        assert not reported  # No success while the previous worker is still exiting.
        cleaned.append(True)
        return 0
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=os.fdopen(reader, 'rb', buffering=0), wait=wait)
    def report(identifier, status, message):
        assert cleaned and node.process is None and not node.busy
        assert node.ready(Trigger.Request(), Trigger.Response()).success
        reported.append((identifier, status, message))
    node.report = report
    monkeypatch.setattr(BRIDGE.subprocess, 'Popen', lambda *args, **kwargs: process)
    try:
        node.forward(payload)
        assert reported == [(payload['id'], 'succeeded', response['message'])]
    finally:
        process.stdout.close()


@pytest.mark.parametrize('terminal_reply', [True, False])
def test_cancellation_allows_remote_arm_and_gripper_cleanup_to_finish(terminal_reply, monkeypatch):
    node = bridge()
    node.host, node.container, node.busy = 'robot@host', 'cooked_deploy', True
    payload = BRIDGE.trajectory_command(target(), 100_100_000_000)
    reader, writer = os.pipe()
    if terminal_reply:
        response = dict(id=payload['id'], status='canceled', message='Hand canceled; arm inactive and stationary')
        os.write(writer, (json.dumps(response)+'\n').encode())
    os.close(writer)
    clock = [0.]
    cleanup_complete_at = 20.
    def wait(timeout):
        assert process.stdin.closed
        # Even if stdout closes early, the owned worker gets time to finish its
        # gripper cancellation and confirmed arm deactivation before being killed.
        assert timeout >= max(0., cleanup_complete_at-clock[0])
        clock[0] = max(clock[0], cleanup_complete_at)
        return 0
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=os.fdopen(reader, 'rb', buffering=0),
                              wait=wait, terminate=Mock(), kill=Mock())
    def popen(*args, **kwargs):
        node.cancel.set()  # Cancellation arrives after dispatch, not before it.
        return process
    def select(readers, *args):
        clock[0] += 1.
        available_at = cleanup_complete_at if terminal_reply else 5.
        return (readers if clock[0] >= available_at else [], [], [])
    monkeypatch.setattr(BRIDGE.subprocess, 'Popen', popen)
    monkeypatch.setattr(BRIDGE.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(BRIDGE.select, 'select', select)
    try:
        node.forward(payload)
        assert clock[0] >= cleanup_complete_at and not node.busy
        assert node.report.call_args.args[1] == ('canceled' if terminal_reply else 'failed')
        process.terminate.assert_not_called()
        process.kill.assert_not_called()
    finally:
        process.stdout.close()


def test_cancel_before_dispatch_never_starts_ssh(monkeypatch):
    node = bridge()
    node.busy = True
    node.cancel.set()
    popen = Mock()
    monkeypatch.setattr(BRIDGE.subprocess, 'Popen', popen)
    node.forward(BRIDGE.trajectory_command(target(), 100_100_000_000))
    popen.assert_not_called()
    assert node.report.call_args.args[1] == 'canceled' and not node.busy


def test_dry_run_and_live_bridges_cannot_share_a_command_domain(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', f'test-{os.getpid()}')
    first = BRIDGE.acquire_domain_lock()
    try:
        with pytest.raises(RuntimeError, match='already running'):
            BRIDGE.acquire_domain_lock()
    finally:
        first.close()
    second = BRIDGE.acquire_domain_lock()
    second.close()
