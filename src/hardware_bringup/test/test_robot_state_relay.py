"""The SSH adapter only reads states, bounds buffering and stops stale output."""
import ast
import importlib.util
import io
import json
import math
from pathlib import Path
import shlex
from types import SimpleNamespace
import threading
from unittest.mock import Mock

from builtin_interfaces.msg import Time
import pytest


SPEC = importlib.util.spec_from_file_location('robot_state_relay',
    Path(__file__).parents[1]/'scripts/robot_state_relay.py')
RELAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RELAY)

# Run the actual inline merger, without starting ROS, SSH or robot processes.
MERGE_SCOPE = {'math': math}
MERGE_AST = next(item for item in ast.parse(RELAY.REMOTE_READER).body
                 if isinstance(item, ast.FunctionDef) and item.name == 'measured_state')
exec(compile(ast.Module(body=[MERGE_AST], type_ignores=[]), '<remote merger>', 'exec'), MERGE_SCOPE)
MEASURED_STATE = MERGE_SCOPE['measured_state']


def joint_message(names, positions, velocity=None, effort=None, stamp=100.):
    sec, ns = divmod(round(stamp*1e9), 10**9)
    return SimpleNamespace(name=names, position=positions,
        velocity=[] if velocity is None else velocity, effort=[] if effort is None else effort,
        header=SimpleNamespace(frame_id='base', stamp=SimpleNamespace(sec=sec, nanosec=ns)))


def aggregate():
    names = [f'clare_fr3_joint{i}' for i in range(1, 8)]+['clare_fr3_finger_joint1', 'clare_fr3_finger_joint2']
    return joint_message(names, [.1]*7+[0., 0.], [.2]*7+[0., 0.], [.3]*7+[0., 0.])


@pytest.mark.parametrize('prefix', ['', 'clare_'])
def test_direct_gripper_measurements_override_aggregate_defaults_with_exact_names(prefix):
    arm = aggregate()
    # Reversed source order and different openings expose incorrect index/mimic assumptions.
    hand = joint_message([prefix+'fr3_finger_joint2', prefix+'fr3_finger_joint1'],
                         [.035, .039], [.002, .001], [.02, .01])
    data = MEASURED_STATE(arm, hand, 100_100_000_000)
    assert data['name'] == arm.name
    assert data['position'] == [.1]*7+[.039, .035]
    assert data['velocity'] == [.2]*7+[.001, .002]
    assert data['effort'] == [.3]*7+[.01, .02]
    assert data['capture_age'] == pytest.approx(.1)
    assert arm.position[-2:] == [0., 0.] and hand.position == [.035, .039]


@pytest.mark.parametrize('hand', [None,
    joint_message(['fr3_finger_joint1', 'fr3_finger_joint2'], [.039]*2, stamp=99.5),
    joint_message(['fr3_finger_joint1', 'fr3_finger_joint2'], [.039]*2, stamp=100.2),
    joint_message(['fr3_finger_joint1'], [.039]),
    joint_message(['fr3_finger_joint1', 'fr3_finger_joint2'], [.039]),
    joint_message(['fr3_finger_joint1', 'fr3_finger_joint1', 'fr3_finger_joint2'], [.039]*3),
    joint_message(['fr3_finger_joint1', 'clare_fr3_finger_joint1', 'fr3_finger_joint2'], [.039]*3),
    joint_message(['fr3_finger_joint1', 'fr3_finger_joint2'], [float('nan'), .039]),
])
def test_missing_stale_future_or_ambiguous_gripper_omits_defaults_and_preserves_arm(hand):
    data = MEASURED_STATE(aggregate(), hand, 100_100_000_000)
    assert data['name'] == [f'clare_fr3_joint{i}' for i in range(1, 8)]
    assert data['position'] == [.1]*7
    assert data['velocity'] == [.2]*7 and data['effort'] == [.3]*7


def test_gripper_optional_vectors_are_not_invented_and_arm_only_inputs_gain_fingers():
    arm = aggregate()
    hand = joint_message(['fr3_finger_joint1', 'fr3_finger_joint2'], [.039]*2)
    data = MEASURED_STATE(arm, hand, 100_100_000_000)
    assert data['velocity'] == [] and data['effort'] == []
    arm = joint_message(arm.name[:7], arm.position[:7])
    data = MEASURED_STATE(arm, hand, 100_100_000_000)
    assert data['position'] == [.1]*7+[.039]*2
    assert len(data['name']) == 9
    assert data['velocity'] == [] and data['effort'] == []


def test_oldest_component_age_is_preserved_for_transport_delay_validation():
    hand = joint_message(['fr3_finger_joint1', 'fr3_finger_joint2'], [.039]*2, stamp=99.7)
    data = MEASURED_STATE(aggregate(), hand, 100_100_000_000)
    assert data['capture_age'] == pytest.approx(.4)
    assert "capture_age=max(age, data.get('capture_age', age))" in RELAY.REMOTE_READER
    clock = RELAY.StreamClock()
    clock.check(1000., .01, 10.)
    with pytest.raises(ValueError, match='buffered'):
        clock.check(1000.1, data['capture_age'], 10.3)


def packet(stamp=200, position=.1):
    return dict(stamp=[stamp, 123], frame_id='base_link',
                name=[f'clare_fr3_joint{i}' for i in range(1, 8)],
                position=[position]*7, velocity=[0.]*7, effort=[],
                sent_monotonic=1000., capture_age=.01)


def node():
    result = RELAY.RobotStateRelay.__new__(RELAY.RobotStateRelay)
    result.command, result.latest, result.process = ['fake-ssh'], None, None
    result.lock, result.stop = threading.Lock(), threading.Event()
    result.process_lock = threading.Lock()
    result.publisher, result.last_warning = Mock(), 0.
    result.get_clock = Mock(return_value=SimpleNamespace(now=lambda:
        SimpleNamespace(to_msg=lambda: Time(sec=100, nanosec=5))))
    result.get_logger = Mock(return_value=Mock())
    return result


def test_names_positions_and_vectors_are_unchanged_but_stamp_is_local_receipt():
    original = packet()
    message, source_stamp = RELAY.decode_state(json.dumps(original), Time(sec=100, nanosec=5))
    assert source_stamp == (200, 123)
    assert message.header.stamp == Time(sec=100, nanosec=5)
    assert message.header.frame_id == original['frame_id']
    assert message.name == original['name']
    assert list(message.position) == original['position']
    assert list(message.velocity) == original['velocity']
    assert list(message.effort) == original['effort']
    assert original == packet()


@pytest.mark.parametrize('change', [
    lambda p: p.update(name=[]),
    lambda p: p.update(name=['same']*7),
    lambda p: p.update(name=['x']*33, position=[0.]*33),
    lambda p: p.update(position=[0.]*6),
    lambda p: p['position'].__setitem__(0, float('nan')),
    lambda p: p['position'].__setitem__(0, float('inf')),
    lambda p: p['position'].__setitem__(0, True),
    lambda p: p.update(velocity=[0.]*6),
    lambda p: p.update(stamp=[200, 10**9]),
    lambda p: p.update(stamp=[True, 0]),
])
def test_malformed_or_nonfinite_state_is_rejected(change):
    value = packet()
    change(value)
    with pytest.raises((ValueError, TypeError, AssertionError)):
        RELAY.decode_state(json.dumps(value), Time())


def test_packet_size_is_bounded():
    with pytest.raises(ValueError, match='large'):
        RELAY.decode_state(' '*65537, Time())


def test_command_is_quoted_and_only_subscribes_in_existing_container():
    command = RELAY.ssh_command('robot@192.168.106.24', 'cooked_deploy', '/clare/joint_states')
    assert command[:2] == ['ssh', '-T']
    assert 'BatchMode=yes' in command and 'StrictHostKeyChecking=yes' in command
    assert command[-3:] == ['--', 'robot@192.168.106.24', command[-1]]
    remote = shlex.split(command[-1])
    assert remote[:6] == ['docker', 'exec', '-i', 'cooked_deploy', 'bash', '-lc']
    assert remote[-1].startswith('source /opt/ros/humble/setup.bash; exec ')
    reader = shlex.split(remote[-1].split('; exec ', 1)[1])
    assert reader[:5] == ['env', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp', 'python3', '-u', '-c']
    assert reader[5:] == [RELAY.REMOTE_READER, '/clare/joint_states']
    assert not any(part.startswith('ROS_DOMAIN_ID=') for part in reader[:5])
    assert 'ros2 launch' not in command[-1]
    parsed = ast.parse(RELAY.REMOTE_READER)
    calls = [item.func.attr for item in ast.walk(parsed)
             if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)]
    assert 'create_subscription' in calls
    assert not set(calls).intersection({'create_publisher', 'create_client', 'create_service'})
    assert 'sys.stdin.buffer.read()' in RELAY.REMOTE_READER
    assert 'rclpy.try_shutdown()' in RELAY.REMOTE_READER


@pytest.mark.parametrize('args', [('-oProxyCommand=bad', 'cooked_deploy', '/clare/joint_states'),
                                  ('robot@host;bad', 'cooked_deploy', '/clare/joint_states'),
                                  ('robot@host', 'container;bad', '/clare/joint_states'),
                                  ('robot@host', 'container', '/topic;bad')])
def test_command_arguments_cannot_become_shell_commands_or_ssh_options(args):
    with pytest.raises(ValueError):
        RELAY.ssh_command(*args)


def test_latest_slot_publishes_once_and_rejects_stale_packets(monkeypatch):
    value = node()
    message, _ = RELAY.decode_state(json.dumps(packet()), Time(sec=100))
    monkeypatch.setattr(RELAY.time, 'monotonic', lambda: 10.)
    value.latest = message, 9.9
    value._publish()
    value._publish()
    value.publisher.publish.assert_called_once_with(message)
    value.latest = message, 9.49
    value._publish()
    value.publisher.publish.assert_called_once()
    assert value.latest is None


def test_stream_reconnects_and_discards_logs_duplicate_and_older_capture(monkeypatch):
    value = node()
    streams = []
    for lines in ([b'ROS startup log\n', json.dumps(packet(200, .2)).encode()+b'\n',
                   json.dumps(packet(200, .9)).encode()+b'\n', json.dumps(packet(199, .8)).encode()+b'\n'],
                  [json.dumps(packet(201, .3)).encode()+b'\n']):
        streams.append(SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b''.join(lines)),
                                       wait=Mock(return_value=0)))
    processes = list(streams)
    delays = []
    def wait(delay):
        delays.append(delay)
        if len(delays) == 2:
            value.stop.set()
        return value.stop.is_set()
    value.stop.wait = wait
    popen = Mock(side_effect=streams)
    monkeypatch.setattr(RELAY.subprocess, 'Popen', popen)
    monkeypatch.setattr(RELAY.time, 'monotonic', lambda: 10.)
    value._read()
    assert popen.call_count == 2 and delays == [2., 2.]
    assert all(process.stdin.closed for process in processes)
    assert list(value.latest[0].position) == [.3]*7
    assert value.process is None
    assert value.latest[0].header.stamp == Time(sec=100, nanosec=5)


def test_close_sends_stdin_eof_and_joins_only_its_reader():
    value = node()
    value.process = SimpleNamespace(stdin=io.BytesIO(), wait=Mock(return_value=0))
    value.worker = Mock()
    value.close()
    assert value.stop.is_set() and value.process.stdin.closed
    value.process.wait.assert_called_once_with(timeout=2.)
    value.worker.join.assert_called_once_with(timeout=4.)


def test_disconnect_escalates_only_its_own_ssh_process():
    process = SimpleNamespace(stdin=io.BytesIO(), terminate=Mock(), kill=Mock(),
        wait=Mock(side_effect=[RELAY.subprocess.TimeoutExpired('ssh', 2),
                               RELAY.subprocess.TimeoutExpired('ssh', 1), 0]))
    node()._disconnect(process)
    assert process.stdin.closed
    process.terminate.assert_called_once()
    process.kill.assert_called_once()


def test_transport_buffered_states_are_rejected_before_local_restamping():
    clock = RELAY.StreamClock()
    value = packet()
    # Different machine boot clocks are harmless; only excess delay counts.
    RELAY.decode_state(json.dumps(value), Time(sec=100), clock=clock, received=10.)
    value['sent_monotonic'] += .1
    value['stamp'][0] += 1
    with pytest.raises(ValueError, match='buffered'):
        RELAY.decode_state(json.dumps(value), Time(sec=101), clock=clock, received=11.)
    # A current observation after the delayed packet is accepted immediately.
    value['sent_monotonic'] += 1.
    message, _ = RELAY.decode_state(json.dumps(value), Time(sec=102), clock=clock, received=11.1)
    assert message.header.stamp == Time(sec=102)


def test_source_capture_age_and_transport_delay_share_the_freshness_budget():
    clock = RELAY.StreamClock()
    clock.check(1000., .01, 10.)
    with pytest.raises(ValueError, match='buffered'):
        clock.check(1000.1, .4, 10.25)  # .4 seconds source age + .15 excess transport delay.


@pytest.mark.parametrize('sent,age', [(float('nan'), .01), (1000., float('inf')),
                                     (1000., .51), (1000., -.051), (-1., .01), (True, .01)])
def test_invalid_transport_timing_is_rejected(sent, age):
    with pytest.raises(ValueError, match='timing'):
        RELAY.StreamClock().check(sent, age, 10.)


def test_reconnect_uses_a_new_clock_baseline():
    clock = RELAY.StreamClock()
    clock.check(1000., .01, 10.)
    with pytest.raises(ValueError):
        clock.check(5., .01, 20.)
    RELAY.StreamClock().check(5., .01, 20.)  # A new subscriber after a NUC restart.


def test_disconnect_is_serialised_between_close_and_reader_cleanup():
    value = node()
    entered, release = threading.Event(), threading.Event()
    waits = []
    def wait(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            entered.set()
            assert release.wait(1.)
            raise RELAY.subprocess.TimeoutExpired('ssh', timeout)
        return 0
    process = SimpleNamespace(stdin=io.BytesIO(), terminate=Mock(), kill=Mock(), wait=wait)
    first = threading.Thread(target=value._disconnect, args=(process,))
    second = threading.Thread(target=value._disconnect, args=(process,))
    first.start()
    assert entered.wait(1.)
    second.start()
    release.set()
    first.join(timeout=1.)
    second.join(timeout=1.)
    assert not first.is_alive() and not second.is_alive()
    assert waits == [2., 1., 2.]
    process.terminate.assert_called_once()
    process.kill.assert_not_called()
