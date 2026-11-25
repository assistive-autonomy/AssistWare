"""Velocity freshness and transport ownership without any SSH or robot access."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from builtin_interfaces.msg import Time
from geometry_msgs.msg import TwistStamped
import pytest
from std_srvs.srv import Trigger


SCRIPTS = Path(__file__).parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('twist_bridge_under_test', SCRIPTS/'twist_bridge.py')
TWIST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TWIST)


def command():
    message = TwistStamped()
    message.header.stamp.sec, message.header.frame_id = 100, 'base'
    message.twist.linear.x, message.twist.angular.z = .01, .05
    return message


def bridge():
    node = TWIST.TwistBridge.__new__(TWIST.TwistBridge)
    node.execute, node.host, node.container = False, 'robot@host', 'cooked_deploy'
    node.lock, node.stop = threading.Lock(), threading.Event()
    node.session_stop, node.rearm = threading.Event(), threading.Event()
    node.session_finished = threading.Event()
    node.get_logger = Mock()
    node.phase, node.not_before = 'ready', 0
    node.pending = node.process = None
    node.feedback = 'base', 10., time.monotonic()
    node.fault, node.terminal_received = None, False
    node.sequence, node.last_stamp = 0, 0
    node.status, node.target, node.measured = Mock(), Mock(), Mock()
    now = SimpleNamespace(nanoseconds=100_100_000_000)
    now.to_msg = lambda: Time(sec=now.nanoseconds//10**9, nanosec=now.nanoseconds % 10**9)
    node.get_clock = Mock(return_value=SimpleNamespace(now=lambda: now))
    return node


def packet(**changes):
    value = dict(state='ready', message='Dry run', token=11., frame_id='base',
                 measured=[.4, 0., .3, 0., 0., 0., 1.],
                 target=[.41, 0., .3, 0., 0., 0., 1.], active=False)
    value.update(changes)
    return value


def test_fresh_twist_preserves_units_frame_and_original_feedback_token():
    result = TWIST.twist_command(command(), 100_100_000_000, 'base', 10., .01)
    assert result == dict(velocity=[.01, 0., 0., 0., 0., .05], frame_id='base', token=10.)


def test_finite_six_axis_commands_are_not_subject_to_the_old_speed_caps():
    message = command()
    message.twist.linear.x, message.twist.linear.z = -.02, -.001
    message.twist.angular.x, message.twist.angular.z = -.01, -.02
    assert TWIST.twist_command(message, 100_100_000_000, 'base', 10., .01)['velocity'] == [
        -.02, 0., -.001, -.01, 0., -.02]
    message.twist.linear.x, message.twist.angular.z = .3, .4
    velocity = TWIST.twist_command(message, 100_100_000_000, 'base', 10., .01)['velocity']
    assert velocity[0] == .3 and velocity[5] == .4


@pytest.mark.parametrize('change', [
    lambda msg: setattr(msg.header.stamp, 'sec', 0),
    lambda msg: setattr(msg.header.stamp, 'sec', 99),
    lambda msg: setattr(msg.header.stamp, 'sec', 101),
    lambda msg: setattr(msg.header, 'frame_id', ''),
    lambda msg: setattr(msg.header, 'frame_id', 'tool'),
    lambda msg: setattr(msg.twist.linear, 'x', float('nan')),
    lambda msg: setattr(msg.twist.linear, 'x', float('inf')),
    lambda msg: setattr(msg.twist.angular, 'z', float('nan')),
])
def test_unsupported_twists_never_reach_outbound_queue(change):
    node, message = bridge(), command()
    change(message)
    node.receive_twist(message)
    assert node.pending is None and node.sequence == 0
    assert json.loads(node.status.publish.call_args.args[0].data)['state'] == 'rejected'


@pytest.mark.parametrize('feedback', [None, ('base', 10., 0.)])
def test_missing_or_stale_feedback_cannot_authorize_motion(feedback):
    node = bridge()
    node.feedback = feedback
    node.receive_twist(command())
    assert node.pending is None
    assert not node.ready(Trigger.Request(), Trigger.Response()).success


def test_newest_only_queue_does_not_refresh_tokens_replay_or_accept_duplicates():
    node = bridge()
    first, second = command(), command()
    second.header.stamp.nanosec = 50_000_000
    second.twist.linear.x = .015
    node.receive_twist(first)
    node.receive_twist(second)
    node.feedback = 'base', 11., time.monotonic()
    wire = json.loads(node.take_command())
    assert wire['velocity'][0] == .015 and wire['seq'] == 2
    assert wire['token'] == 10.  # New feedback never freshens an old velocity.
    assert node.take_command() is None
    node.receive_twist(second)
    assert node.pending is None and node.sequence == 2


def test_queued_sample_that_ages_before_pipe_write_is_dropped(monkeypatch):
    node = bridge()
    node.receive_twist(command())
    monkeypatch.setattr(TWIST.time, 'monotonic', lambda: node.feedback[2]+.201)
    assert node.take_command() is None and node.pending is None


def test_rejected_new_sample_drops_any_older_not_yet_sent_velocity():
    node = bridge()
    node.receive_twist(command())
    invalid = command()
    invalid.twist.linear.x = float('nan')
    node.receive_twist(invalid)
    assert node.take_command() is None


def test_remote_feedback_updates_local_pose_readbacks_with_pc_receipt_stamp():
    node = bridge()
    node.receive_packet(packet(target=[.41, 0., .3, 0., 0., 0., 1.0004]))
    measured = node.measured.publish.call_args.args[0]
    target = node.target.publish.call_args.args[0]
    assert measured.pose.position.x == .4 and target.pose.position.x == .41
    assert target.pose.orientation.w == 1.
    assert target.header.frame_id == 'base'
    assert target.header.stamp == Time(sec=100, nanosec=100_000_000)
    assert node.feedback[:2] == ('base', 11.)
    assert node.ready(Trigger.Request(), Trigger.Response()).success


@pytest.mark.parametrize('change', [
    {'frame_id': 'world'}, {'token': 10.}, {'token': float('nan')}, {'active': 1},
    {'target': [0.]*7}, {'measured': [.4, 0., float('inf'), 0., 0., 0., 1.]},
])
def test_corrupt_or_replayed_remote_feedback_cannot_change_pose(change):
    node = bridge()
    with pytest.raises(ValueError):
        node.receive_packet(packet(**change))
    assert node.feedback[1] == 10.
    node.target.publish.assert_not_called()


def test_stop_service_stops_only_this_session_and_rejects_later_twists():
    node = bridge()
    node.receive_twist(command())
    response = node.request_stop(Trigger.Request(), Trigger.Response())
    assert response.success and node.session_stop.is_set() and not node.stop.is_set() and node.pending is None
    assert not node.ready(Trigger.Request(), Trigger.Response()).success
    node.receive_twist(command())
    assert node.pending is None


@pytest.mark.parametrize('phase', ['starting', 'stopping', 'idle', 'fault'])
def test_late_twists_do_not_overwrite_stop_or_fault_status(phase):
    node = bridge()
    node.phase = phase
    node.report('failed' if phase == 'fault' else 'stopped', 'Previous terminal result')
    before = node.status.publish.call_args
    node.receive_twist(command())
    assert node.pending is None and node.sequence == 0
    assert node.status.publish.call_args == before


def test_rearming_clears_previous_stop_but_a_new_stop_is_not_lost():
    node = bridge()
    node.phase = 'idle'
    node.session_stop.set()
    response = node.ready(Trigger.Request(), Trigger.Response())
    assert not response.success and node.rearm.is_set() and not node.session_stop.is_set()
    node.request_stop(Trigger.Request(), Trigger.Response())
    assert node.session_stop.is_set() and node.phase == 'stopping'


def pipes():
    reader, writer = os.pipe()
    input_reader, input_writer = os.pipe()
    process = SimpleNamespace(stdout=os.fdopen(reader, 'rb', buffering=0),
        stdin=os.fdopen(input_writer, 'wb', buffering=0), wait=Mock(return_value=0),
        terminate=Mock(), kill=Mock())
    return process, writer, input_reader


def test_persistent_session_sends_each_original_sample_once_then_confirms_stop(monkeypatch):
    node = bridge()
    node.receive_twist(command())
    process, output, input_fd = pipes()
    received = []
    def peer():
        os.write(output, b'ROS startup log\n'+(json.dumps(packet())+'\n').encode())
        with os.fdopen(input_fd, 'rb', buffering=0) as stream:
            received.append(json.loads(stream.readline()))
            os.write(output, b'{"state":"stopped","message":"Controller inactive","active":false}\n')
            assert stream.readline() == b''
        os.close(output)
    thread = threading.Thread(target=peer)
    thread.start()
    popen = Mock(return_value=process)
    builder = Mock(return_value=['fake-ssh'])
    monkeypatch.setattr(TWIST.subprocess, 'Popen', popen)
    monkeypatch.setattr(TWIST, 'ssh_command', builder)
    try:
        assert node.run_session()
        thread.join(timeout=1.)
        assert not thread.is_alive()
        assert len(received) == 1 and received[0]['seq'] == 1 and received[0]['token'] == 10.
        assert node.terminal_received and not node.stop.is_set() and node.fault is None
        builder.assert_called_once_with('robot@host', 'cooked_deploy', {'execute': False},
            worker='remote_twist_control.py', helpers=('remote_control', 'cartesian_velocity'))
        popen.assert_called_once()
        assert process.stdin.closed
        process.terminate.assert_not_called()
    finally:
        process.stdout.close()


def test_eof_faults_without_reconnect_or_velocity_replay(monkeypatch):
    node = bridge()
    process, output, input_fd = pipes()
    os.close(output)
    popen = Mock(return_value=process)
    monkeypatch.setattr(TWIST.subprocess, 'Popen', popen)
    monkeypatch.setattr(TWIST, 'ssh_command', lambda *_, **__: ['fake-ssh'])
    try:
        assert not node.run_session()
        assert not node.stop.is_set() and node.session_stop.is_set() and not node.terminal_received
        assert 'without confirmed stop' in node.fault
        popen.assert_called_once()
        assert process.stdin.closed
    finally:
        process.stdout.close()
        os.close(input_fd)


def test_stop_closes_stdin_and_waits_for_remote_terminal_packet(monkeypatch):
    node = bridge()
    node.stop.set()
    process, output, input_fd = pipes()
    def peer():
        with os.fdopen(input_fd, 'rb', buffering=0) as stream:
            assert stream.read() == b''
        os.write(output, b'{"state":"stopped","message":"Stopped without motion","active":false}\n')
        os.close(output)
    thread = threading.Thread(target=peer)
    thread.start()
    monkeypatch.setattr(TWIST.subprocess, 'Popen', lambda *_, **__: process)
    monkeypatch.setattr(TWIST, 'ssh_command', lambda *_, **__: ['fake-ssh'])
    try:
        assert node.run_session()
        thread.join(timeout=1.)
        assert not thread.is_alive()
        assert node.terminal_received and node.fault is None and process.stdin.closed
    finally:
        process.stdout.close()


def wait_until(condition, timeout=1.):
    deadline = time.monotonic()+timeout
    while not condition():
        assert time.monotonic() < deadline, 'Timed out waiting for the simulated bridge'
        time.sleep(.002)


def test_two_confirmed_sessions_rearm_without_restarting_node_or_replaying_old_commands(monkeypatch):
    node = bridge()
    node.phase, node.feedback = 'starting', None
    processes, peers, received, errors = [], [], [[], []], []
    for index in range(2):
        process, output, input_fd = pipes()
        processes.append(process)
        def peer(index=index, output=output, input_fd=input_fd):
            try:
                os.write(output, (json.dumps(packet(token=11.+index*10,
                    measured=[.4+index*.01, 0., .3, 0., 0., 0., 1.]))+'\n').encode())
                with os.fdopen(input_fd, 'rb', buffering=0) as stream:
                    received[index].append(json.loads(stream.readline()))
                    assert stream.readline() == b''
                os.write(output, b'{"state":"stopped","message":"Controller inactive","active":false}\n')
            except Exception as error:
                errors.append(error)
            finally:
                os.close(output)
        peers.append(threading.Thread(target=peer))
    popen = Mock(side_effect=processes)
    monkeypatch.setattr(TWIST.subprocess, 'Popen', popen)
    monkeypatch.setattr(TWIST, 'ssh_command', lambda *_, **__: ['fake-ssh'])
    worker = threading.Thread(target=node.forward)
    worker.start()
    peers[0].start()
    try:
        wait_until(lambda: node.phase == 'ready')
        assert node.ready(Trigger.Request(), Trigger.Response()).success
        clock = node.get_clock().now()
        clock.nanoseconds = 100_150_000_000
        first = command()
        first.header.stamp.nanosec = 150_000_000
        node.receive_twist(first)
        wait_until(lambda: bool(received[0]))
        node.request_stop(Trigger.Request(), Trigger.Response())
        wait_until(lambda: node.phase == 'idle')
        assert not node.stop.is_set() and node.fault is None
        assert node.pending is None and node.feedback is None
        assert json.loads(node.status.publish.call_args.args[0].data)['state'] == 'stopped'
        assert popen.call_count == 1  # A confirmed stop never automatically starts motion.

        clock.nanoseconds = 100_200_000_000
        response = node.ready(Trigger.Request(), Trigger.Response())
        assert not response.success and 'Preparing a new' in response.message
        peers[1].start()
        wait_until(lambda: node.phase == 'ready')
        assert node.ready(Trigger.Request(), Trigger.Response()).success
        assert node.not_before == 100_200_000_000
        node.receive_twist(first)  # Still fresh by age, but belongs to the previous session.
        assert node.pending is None and node.sequence == 1
        clock.nanoseconds = 100_250_000_000
        second = command()
        second.header.stamp.nanosec = 250_000_000
        node.receive_twist(second)
        wait_until(lambda: bool(received[1]))
        node.request_stop(Trigger.Request(), Trigger.Response())
        wait_until(lambda: node.phase == 'idle')
        assert [items[0]['seq'] for items in received] == [1, 2]
        assert [items[0]['token'] for items in received] == [11., 21.]
        assert popen.call_count == 2 and not node.stop.is_set() and not errors
    finally:
        node.stop.set()
        node.rearm.set()
        worker.join(timeout=1.)
        for peer in peers:
            if peer.ident is not None:
                peer.join(timeout=1.)
        for process in processes:
            if not process.stdout.closed:
                process.stdout.close()
        assert not worker.is_alive()
    assert popen.call_count == 2  # Closing an idle bridge must not spawn another worker.


def test_fault_latches_until_reset_and_next_ready_starts_a_new_worker(monkeypatch):
    node = bridge()
    process, output, input_fd = pipes()
    os.close(output)
    next_process, next_output, next_input = pipes()
    popen = Mock(side_effect=[process, next_process])
    monkeypatch.setattr(TWIST.subprocess, 'Popen', popen)
    monkeypatch.setattr(TWIST, 'ssh_command', lambda *_, **__: ['fake-ssh'])
    node.receive_twist(command())
    worker = threading.Thread(target=node.forward)
    worker.start()
    try:
        assert node.session_finished.wait(2)
        assert not node.stop.is_set() and node.phase == 'fault'
        response = node.ready(Trigger.Request(), Trigger.Response())
        assert not response.success and 'Fault: Remote stream ended' in response.message
        assert not node.rearm.is_set()
        node.receive_twist(command())
        assert node.pending is None
        assert node.reset(Trigger.Request(), Trigger.Response()).success
        popen.assert_called_once()
        assert not node.ready(Trigger.Request(), Trigger.Response()).success
        os.write(next_output, (json.dumps(packet())+'\n').encode())
        wait_until(lambda: node.phase == 'ready')
        assert node.ready(Trigger.Request(), Trigger.Response()).success
        assert node.take_command() is None
        assert not node.reset(Trigger.Request(), Trigger.Response()).success
    finally:
        node.stop.set()
        node.rearm.set()
        os.close(next_output)
        worker.join(timeout=2.)
        assert not worker.is_alive()
        os.close(input_fd)
        os.close(next_input)


def test_reset_rejected_while_cleaning_up_fault():
    node = bridge()
    node.fail('Tracking error')
    assert not node.reset(Trigger.Request(), Trigger.Response()).success
    assert 'Tracking error' in node.ready(Trigger.Request(), Trigger.Response()).message
    assert node.session_stop.is_set() and not node.stop.is_set()


@pytest.mark.parametrize('active', [True, None])
def test_stop_packet_must_explicitly_confirm_inactive_controller(active):
    node = bridge()
    with pytest.raises(ValueError, match='inactive controller'):
        node.receive_packet(dict(state='stopped', message='Unconfirmed stop', active=active))
    assert not node.terminal_received


def test_clean_stop_packet_with_failed_worker_exit_cannot_rearm(monkeypatch):
    node = bridge()
    process, output, input_fd = pipes()
    process.wait.return_value = 1
    os.write(output, b'{"state":"stopped","message":"Controller inactive","active":false}\n')
    os.close(output)
    monkeypatch.setattr(TWIST.subprocess, 'Popen', lambda *_, **__: process)
    monkeypatch.setattr(TWIST, 'ssh_command', lambda *_, **__: ['fake-ssh'])
    try:
        assert not node.run_session()
        assert not node.stop.is_set() and 'exit was not clean' in node.fault
        assert not node.ready(Trigger.Request(), Trigger.Response()).success
    finally:
        os.close(input_fd)


def test_actual_ros_node_defaults_to_dry_run_and_exposes_only_cartesian_endpoints(monkeypatch):
    import rclpy
    from rclpy.context import Context

    worker = Mock()
    monkeypatch.setattr(TWIST.threading, 'Thread', lambda **_: worker)
    context = Context()
    rclpy.init(context=context, domain_id=99)
    node = TWIST.TwistBridge(context=context)
    try:
        assert not node.execute
        assert dict(node.get_topic_names_and_types())['/fr3_hardware/twist'] == ['geometry_msgs/msg/TwistStamped']
        assert dict(node.get_topic_names_and_types())['/fr3_hardware/target_pose'] == ['geometry_msgs/msg/PoseStamped']
        services = dict(node.get_service_names_and_types())
        assert services['/fr3_hardware/twist_ready'] == ['std_srvs/srv/Trigger']
        assert services['/fr3_hardware/twist_stop'] == ['std_srvs/srv/Trigger']
        assert services['/fr3_hardware/twist_reset'] == ['std_srvs/srv/Trigger']
        worker.start.assert_called_once()
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown(context=context)
