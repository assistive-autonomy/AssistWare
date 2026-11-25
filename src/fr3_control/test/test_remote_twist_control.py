"""Cartesian protocol and controller checks without network or hardware access."""
import importlib.util
import json
from pathlib import Path
import shlex
import socket
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

import pytest

SCRIPTS = Path(__file__).parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
import control_bridge
import remote_twist_control as worker


def controller(state='inactive'):
    interfaces = [name+'/effort' for name in worker.JOINTS]
    return SimpleNamespace(name=worker.CONTROLLER, type='crisp_controllers/CartesianController',
        state=state, required_command_interfaces=interfaces,
        claimed_interfaces=interfaces.copy() if state == 'active' else [])


@pytest.mark.parametrize('state', ['active', 'inactive'])
def test_cartesian_profile_has_nonzero_task_gains_and_exact_effort_owner(state):
    target = controller(state)
    assert worker.check_controller([target], worker.PARAMETERS.copy()) is target
    assert worker.PARAMETERS['task.k_pos_x'] == 400.
    assert worker.PARAMETERS['task.k_rot_x'] == 30.
    other = controller('active')
    other.name = 'joint_impedance_controller'
    with pytest.raises(RuntimeError, match='Another command controller'):
        worker.check_controller([target, other], worker.PARAMETERS)


@pytest.mark.parametrize('key,value', [('base_frame', 'world'), ('end_effector_frame', 'flange'),
    ('task.k_pos_x', 0.), ('limit_torques', False), ('max_delta_tau', 1.),
    ('nullspace.weights.clare_fr3_joint7.value', 150.)])
def test_unexpected_controller_parameters_fail_before_activation(key, value):
    with pytest.raises(RuntimeError, match='Unexpected'):
        worker.check_controller([controller()], worker.PARAMETERS | {key: value})


def description(extra=''):
    return ('<robot name="test"><link name="base"/><link name="clare_fr3_hand_tcp"/>'
            '<joint name="tcp" type="fixed"><parent link="base"/>'
            '<child link="clare_fr3_hand_tcp"/></joint>'+extra+'</robot>')


def test_actual_model_root_and_tcp_chain_are_checked_because_crisp_ignores_pose_headers():
    worker.check_description(description())
    with pytest.raises(RuntimeError, match='root base'):
        worker.check_description(description().replace('name="base"', 'name="world"'))
    with pytest.raises(RuntimeError, match='Uncontrolled movable'):
        worker.check_description(description().replace('type="fixed"', 'type="revolute"'))


def command(token=10., seq=0):
    return dict(velocity=[.01, 0., 0., 0., 0., 0.], frame_id='base', token=token, seq=seq)


def test_fresh_velocity_expires_from_remote_token_even_when_ssh_receives_it_recently():
    stream = worker.CommandStream()
    stream.receive(json.dumps(command()), 10.1)
    assert stream.current(10.24) == ([.01, 0., 0., 0., 0., 0.], True)
    assert stream.current(10.251) == ([0.]*6, False)
    with pytest.raises(ValueError, match='freshness token'):
        stream.receive(json.dumps(command(token=10., seq=1)), 10.201)


def test_two_second_thirty_hz_stream_keeps_integrating_until_explicit_zero():
    from cartesian_velocity import PoseIntegrator

    stream = worker.CommandStream()
    pose = PoseIntegrator([.4, 0., .5], [0., 0., 0., 1.])
    sent = 0
    for tick in range(200):
        elapsed, now = tick*.01, 10.+tick*.01
        if sent < 60 and elapsed+1e-9 >= sent/30:
            sample = command(token=now-.03, seq=sent)
            sample['velocity'][0] = .001
            stream.receive(json.dumps(sample), now)
            sent += 1
        velocity, fresh = stream.current(now)
        assert fresh  # Every 1/30-second interval must fit the watchdog.
        pose.step(velocity, .01)
    assert sent == 60
    assert .0019 < pose.position[0]-.4 < .0021
    zero = command(token=11.97, seq=60)
    zero['velocity'] = [0.]*6
    stream.receive(json.dumps(zero), 12.)
    for tick in range(10):
        pose.step(stream.current(12.+tick*.01)[0], .01)
    assert pose.velocity == [0.]*6
    assert not stream.current(12.221)[1]


@pytest.mark.parametrize('change', [lambda c: c.update(frame_id='world'),
    lambda c: c.update(token=10.01), lambda c: c.update(token=float('nan')),
    lambda c: c.update(seq=True), lambda c: c.update(velocity=[float('nan')]+[0.]*5),
    lambda c: c.update(extra='unsupported')])
def test_invalid_velocity_packets_are_rejected(change):
    payload = command()
    change(payload)
    with pytest.raises(ValueError):
        worker.CommandStream().receive(json.dumps(payload), 10.)


def test_replayed_commands_do_not_replace_a_valid_newer_velocity():
    stream = worker.CommandStream()
    stream.receive(json.dumps(command(seq=2)), 10.)
    for sequence in (1, 2):
        with pytest.raises(ValueError, match='replayed'):
            stream.receive(json.dumps(command(seq=sequence)), 10.01)
    assert stream.current(10.02)[0][0] == .01


def test_remote_stream_accepts_finite_commands_above_the_old_cartesian_caps():
    stream = worker.CommandStream()
    sample = command()
    sample['velocity'] = [.3, -.2, .1, .4, -.5, .6]
    stream.receive(json.dumps(sample), 10.)
    assert stream.current(10.1) == (sample['velocity'], True)


def test_dry_run_never_requires_rt_and_shares_the_existing_remote_robot_lease(monkeypatch):
    worker_lock = '\0assistware.test.twist.'+uuid.uuid4().hex
    monkeypatch.setattr(worker, 'WORKER_LOCK', worker_lock)
    realtime, run = Mock(), Mock(return_value=0)
    monkeypatch.setattr(worker, 'require_realtime', realtime)
    monkeypatch.setattr(worker, 'run', run)
    assert worker.execute({'execute': False}, threading.Event()) == 0
    realtime.assert_not_called()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as held:
        held.bind(worker_lock)
        with pytest.raises(RuntimeError, match='Another robot command worker'):
            worker.execute({'execute': True}, threading.Event())
    assert realtime.call_count == 1
    assert run.call_count == 1


def test_ram_bundle_preserves_existing_joint_worker_and_installs_only_in_memory():
    args = control_bridge.ssh_command('robot@host', 'cooked_deploy', {'execute': False},
        worker='remote_twist_control.py', helpers=('remote_control', 'cartesian_velocity'))
    docker = shlex.split(args[-1])
    assert docker[:5] == ['docker', 'exec', '-i', 'cooked_deploy', 'bash']
    command = docker[-1].split('; exec ', 1)[1]
    python = shlex.split(command)
    script = python[python.index('-c')+1]
    assert "types.ModuleType('cartesian_velocity')" in script
    assert "types.ModuleType('remote_control')" in script
    assert json.loads(python[-1]) == {'execute': False}
    compile(script, '<RAM-only-worker>', 'exec')
    with pytest.raises(ValueError, match='Unknown'):
        control_bridge.ssh_command('robot@host', 'cooked_deploy', {}, worker='../anything.py')
