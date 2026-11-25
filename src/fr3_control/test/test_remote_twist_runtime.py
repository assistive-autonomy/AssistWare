"""Execute the Cartesian worker against an in-memory ROS graph, never hardware."""
import importlib.util
import json
from pathlib import Path
import sys
import threading
import types
from types import SimpleNamespace

import pytest


SCRIPTS = Path(__file__).parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('twist_runtime_under_test', SCRIPTS/'remote_twist_control.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)
HOME = [0., -.7854, 0., -2.3562, 0., 1.5708, .7854]


@pytest.fixture
def graph(monkeypatch):
    state = SimpleNamespace(tick=1., stop=threading.Event(), scenario='deadman', events=[],
        publishers={}, subscriptions={}, reference=[.4, 0., .5, 0., 0., 0., 1.],
        reader=None, first_command=None, activation_time=None, live_poses=0, integrators=[],
        stop_x=None, frozen_pose=None)
    interfaces = [name+'/effort' for name in WORKER.JOINTS]
    state.target = SimpleNamespace(name=WORKER.CONTROLLER, type='crisp_controllers/CartesianController',
        state='inactive', required_command_interfaces=interfaces, claimed_interfaces=[])
    state.controllers = [state.target]

    class Future:
        def __init__(self, value=None, complete=True):
            self.value, self.complete = value, complete
        def done(self):
            return self.complete
        def result(self):
            return self.value

    def stamp(value):
        seconds, nanoseconds = divmod(round(value*1e9), 10**9)
        return SimpleNamespace(sec=seconds, nanosec=nanoseconds)

    def header(value=None):
        return SimpleNamespace(frame_id=WORKER.BASE, stamp=stamp(100.+state.tick if value is None else value))

    def refresh():
        callback = state.subscriptions.get('/clare/joint_state_broadcaster/joint_states')
        if callback is not None:
            age = .2 if state.scenario == 'stale_joints' and state.live_poses >= 2 else 0.
            callback(SimpleNamespace(header=header(100.+state.tick-age), name=list(WORKER.JOINTS),
                position=HOME.copy(), velocity=[0.]*7))

    def advance(seconds):
        state.tick += max(.001, seconds)
        if (state.scenario == 'eof_before_activation' and state.reader is not None
                and len(state.events) >= 3 and state.activation_time is None):
            state.reader()
        if state.scenario == 'stall' and state.live_poses >= 2:
            state.tick += .06
        if state.tick > 8.:
            raise AssertionError('Worker failed to terminate in the simulated time budget')
        refresh()

    class FakeThread:
        def __init__(self, target, daemon):
            assert daemon
            self.target = target
        def start(self):
            state.reader = self.target

    class Stream:
        def current(self, now):
            if state.first_command is None:
                state.first_command = now
            if state.scenario == 'zero':
                if now-state.first_command > .15:
                    state.stop.set()
                return [0.]*6, True
            elapsed = now-(state.activation_time or state.first_command)
            if state.scenario in ('fast_timeout', 'fast_eof', 'fast_freeze'):
                if elapsed > 4.:
                    if state.stop_x is None:
                        state.stop_x = state.reference[0]
                        if state.scenario == 'fast_eof':
                            state.reader()
                    return [.2, 0., 0., 0., 0., 0.], state.scenario == 'fast_eof'
                return [.2, 0., 0., 0., 0., 0.], True
            if state.scenario in ('lagging_translation', 'lagging_rotation', 'lag_then_follow'):
                if elapsed > 3.5:
                    return [0.]*6, False
                return ([.02, 0., 0., 0., 0., 0.] if state.scenario == 'lagging_translation'
                        else [0., 0., 0., .05, .05, .05]), True
            if state.scenario == 'expires_during_seed' and elapsed > .04:
                return [0.]*6, False
            if elapsed > .3:
                if state.scenario == 'eof':
                    state.reader()
                    return [.01, 0., 0., 0., 0., 0.], True
                return [0.]*6, False
            return [.01, 0., 0., 0., 0., 0.], True
        def receive(self, *_):
            raise AssertionError('No non-EOF stdin reads are expected in runtime tests')

    def vector():
        return SimpleNamespace(x=0., y=0., z=0.)

    class PoseStamped:
        def __init__(self):
            self.header = header()
            self.pose = SimpleNamespace(position=vector(), orientation=SimpleNamespace(x=0., y=0., z=0., w=0.))

    class WrenchStamped:
        def __init__(self):
            self.wrench = SimpleNamespace(force=vector(), torque=vector())

    class SwitchRequest:
        STRICT = 2
        def __init__(self, **values):
            self.activate_controllers, self.deactivate_controllers = [], []
            self.__dict__.update(values)

    def description():
        links = ['base']+[f'link{i}' for i in range(7)]+[WORKER.TCP]
        joints = ''.join(f'<joint name="{name}" type="revolute"><parent link="{links[i]}"/>'
                         f'<child link="{links[i+1]}"/></joint>' for i, name in enumerate(WORKER.JOINTS))
        return '<robot>'+''.join(f'<link name="{link}"/>' for link in links)+joints+(
            f'<joint name="tcp" type="fixed"><parent link="link6"/><child link="{WORKER.TCP}"/></joint></robot>')

    class Node:
        def create_subscription(self, kind, topic, callback, qos):
            state.subscriptions[topic] = callback
            refresh()
            return object()
        def create_publisher(self, kind, topic, qos):
            def publish(message):
                state.events.append(('publish', (topic, message)))
                if topic.endswith('/target_pose'):
                    p, q = message.pose.position, message.pose.orientation
                    state.reference = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                    if state.target.state == 'active':
                        state.live_poses += 1
                    if state.scenario != 'target_echo_loss' or state.live_poses < 2:
                        state.subscriptions[topic](message)
                refresh()
            state.publishers[topic] = SimpleNamespace(publish=publish,
                wait_for_all_acked=lambda **_: state.scenario != 'ack_failure')
            return state.publishers[topic]
        def count_publishers(self, topic):
            count = int(topic in state.publishers)
            if (state.scenario == 'foreign_publisher' or
                    (state.scenario == 'publisher_intrusion' and state.live_poses >= 2)) and topic.endswith('/target_pose'):
                count += 1
            return count
        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round((100.+state.tick)*1e9),
                to_msg=lambda: stamp(100.+state.tick)))
        def create_client(self, kind, name):
            def call(request):
                if name.endswith('/list_controllers'):
                    return Future(SimpleNamespace(controller=state.controllers))
                if name.endswith('/get_parameters'):
                    values = ([description()] if request.names == ['robot_description']
                              else [WORKER.PARAMETERS[key] for key in request.names])
                    return Future(SimpleNamespace(values=values))
                if name.endswith('/switch_controller'):
                    if request.activate_controllers:
                        state.events.append(('activate', request))
                        state.activation_time = state.tick
                        state.target.state = 'active'
                        state.target.claimed_interfaces = interfaces.copy()
                        if state.scenario == 'lost_activation':
                            return Future(complete=False)
                    else:
                        state.events.append(('deactivate', request))
                        if state.scenario == 'deactivation_failure':
                            return Future(SimpleNamespace(ok=False))
                        state.target.state, state.target.claimed_interfaces = 'inactive', []
                    return Future(SimpleNamespace(ok=True))
                raise AssertionError('Unexpected remote service '+name)
            return SimpleNamespace(wait_for_service=lambda **_: True, call_async=call)
        def destroy_node(self):
            state.events.append(('destroy', None))

    class TransformException(Exception):
        pass

    class Buffer:
        def __init__(self, **_):
            pass
        def lookup_transform(self, base, tcp, _):
            assert (base, tcp) == (WORKER.BASE, WORKER.TCP)
            age = .2 if state.scenario == 'stale_tf' and state.live_poses >= 2 else 0.
            pose = state.reference.copy()
            elapsed = state.tick-(state.activation_time or state.tick)
            if state.scenario == 'fast_freeze' and elapsed >= 2.5:
                if state.frozen_pose is None:
                    state.frozen_pose = pose.copy()
                pose = state.frozen_pose
            if (state.scenario in ('lagging_translation', 'lagging_rotation')
                    or (state.scenario == 'lag_then_follow' and elapsed < 1.5)):
                pose = [.4, 0., .5, 0., 0., 0., 1.]
            if state.scenario == 'tracking_error' and state.live_poses >= 2:
                pose[0] += .031
            return SimpleNamespace(header=header(100.+state.tick-age), transform=SimpleNamespace(
                translation=SimpleNamespace(x=pose[0], y=pose[1], z=pose[2]),
                rotation=SimpleNamespace(x=pose[3], y=pose[4], z=pose[5], w=pose[6])))

    def module(name, **attributes):
        result = types.ModuleType(name)
        result.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, result)

    module('rclpy', init=lambda **_: None, create_node=lambda _: Node(),
        spin_once=lambda node, timeout_sec: advance(timeout_sec), ok=lambda: True, try_shutdown=lambda: None)
    module('rclpy.duration', Duration=SimpleNamespace)
    module('rclpy.parameter', parameter_value_to_python=lambda value: value)
    module('rclpy.qos', QoSProfile=SimpleNamespace,
        ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=0))
    module('rclpy.signals', SignalHandlerOptions=SimpleNamespace(NO=0))
    module('rclpy.time', Time=lambda: None)
    module('builtin_interfaces.msg', Duration=SimpleNamespace)
    module('controller_manager_msgs.srv', ListControllers=SimpleNamespace(Request=SimpleNamespace),
        SwitchController=SimpleNamespace(Request=SwitchRequest))
    module('rcl_interfaces.srv', GetParameters=SimpleNamespace(Request=SimpleNamespace))
    module('geometry_msgs.msg', PoseStamped=PoseStamped, WrenchStamped=WrenchStamped)
    module('sensor_msgs.msg', JointState=SimpleNamespace)
    module('tf2_ros', Buffer=Buffer, TransformListener=lambda *_: object(), TransformException=TransformException)
    monkeypatch.setattr(WORKER, 'CommandStream', Stream)
    original_integrator = WORKER.PoseIntegrator
    def integrator(*args):
        result = original_integrator(*args)
        state.integrators.append(result)
        return result
    monkeypatch.setattr(WORKER, 'PoseIntegrator', integrator)
    monkeypatch.setattr(WORKER, 'threading', SimpleNamespace(Thread=FakeThread))
    monkeypatch.setattr(WORKER, 'sys', SimpleNamespace(stdin=SimpleNamespace(fileno=lambda: 99)))
    monkeypatch.setattr(WORKER, 'os', SimpleNamespace(read=lambda *_: b''))
    monkeypatch.setattr(WORKER.time, 'monotonic', lambda: state.tick)
    monkeypatch.setattr(WORKER.time, 'sleep', advance)
    return state


def states(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]


def test_dry_run_integrates_preview_without_creating_command_publishers_or_activating(graph, capsys):
    assert WORKER.run(False, graph.stop) == 0
    assert graph.publishers == {}
    assert not {'activate', 'deactivate'} & {name for name, _ in graph.events}
    feedback = states(capsys)
    assert any(item['target'][0] > .4 for item in feedback if 'target' in item)
    assert feedback[-1]['state'] == 'stopped'


def test_zero_only_stream_never_publishes_or_activates(graph, capsys):
    graph.scenario = 'zero'
    assert WORKER.run(True, graph.stop) == 0
    assert not {'publish', 'activate', 'deactivate'} & {name for name, _ in graph.events}
    assert states(capsys)[-1]['state'] == 'stopped'


@pytest.mark.parametrize('scenario', ['deadman', 'eof'])
def test_live_worker_seeds_all_buffers_before_activation_and_ramps_down_on_timeout_or_eof(graph, capsys, scenario):
    graph.scenario = scenario
    assert WORKER.run(True, graph.stop) == 0
    names = [name for name, _ in graph.events]
    before = [value for name, value in graph.events[:names.index('activate')] if name == 'publish']
    for suffix in ('target_pose', 'target_joint', 'target_wrench'):
        assert len([message for topic, message in before if topic.endswith('/'+suffix)]) >= 10
    for topic, message in before:
        if topic.endswith('/target_pose'):
            assert (message.pose.position.x, message.pose.position.y, message.pose.position.z) == (.4, 0., .5)
        elif topic.endswith('/target_joint'):
            assert message.position == HOME and message.velocity == [0.]*7
        else:
            w = message.wrench
            assert (w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z) == (0.,)*6
    positions = [value[1].pose.position.x for name, value in graph.events
                 if name == 'publish' and value[0].endswith('/target_pose')]
    assert positions[-1] > .4
    assert all(0 <= b-a <= .00051 for a, b in zip(positions, positions[1:]))
    assert names.index('activate') < names.index('deactivate') < names.index('destroy')
    assert graph.target.state == 'inactive' and not graph.target.claimed_interfaces
    assert graph.integrators[-1].velocity == [0.]*6
    assert states(capsys)[-1]['state'] == 'stopped'


@pytest.mark.parametrize('scenario', ['stale_joints', 'stale_tf', 'tracking_error', 'stall',
                                    'publisher_intrusion', 'target_echo_loss'])
def test_feedback_timing_tracking_or_exclusivity_failure_deactivates_only_its_owned_controller(graph, capsys, scenario):
    graph.scenario = scenario
    assert WORKER.run(True, graph.stop) == 1
    names = [name for name, _ in graph.events]
    assert 'activate' in names and 'deactivate' in names
    request = next(value for name, value in graph.events if name == 'deactivate')
    assert request.deactivate_controllers == [WORKER.CONTROLLER]
    assert graph.target.state == 'inactive'
    assert states(capsys)[-1]['state'] == 'failed'


def test_lost_activation_response_still_attempts_owned_deactivation(graph, capsys):
    graph.scenario = 'lost_activation'
    assert WORKER.run(True, graph.stop) == 1
    assert [name for name, _ in graph.events].count('activate') == 1
    assert [name for name, _ in graph.events].count('deactivate') == 1
    assert graph.target.state == 'inactive'
    assert 'response unconfirmed' in states(capsys)[-1]['message']


@pytest.mark.parametrize('scenario', ['foreign_controller', 'foreign_publisher', 'already_active'])
def test_existing_command_owners_are_never_taken_over(graph, capsys, scenario):
    graph.scenario = scenario
    if scenario == 'foreign_controller':
        graph.controllers.append(SimpleNamespace(name='another_controller', state='active',
            claimed_interfaces=['joint/effort'], required_command_interfaces=['joint/effort']))
    if scenario == 'already_active':
        graph.target.state = 'active'
        graph.target.claimed_interfaces = graph.target.required_command_interfaces.copy()
    assert WORKER.run(True, graph.stop) == 1
    assert not {'publish', 'activate', 'deactivate'} & {name for name, _ in graph.events}
    assert states(capsys)[-1]['state'] == 'failed'


def test_seed_ack_failure_cannot_activate(graph, capsys):
    graph.scenario = 'ack_failure'
    assert WORKER.run(True, graph.stop) == 1
    assert not {'activate', 'deactivate'} & {name for name, _ in graph.events}
    assert 'not acknowledged' in states(capsys)[-1]['message']


@pytest.mark.parametrize('scenario', ['eof_before_activation', 'expires_during_seed'])
def test_canceled_or_expired_twist_during_seed_never_activates_controller(graph, capsys, scenario):
    graph.scenario = scenario
    assert WORKER.run(True, graph.stop) == 1
    assert not {'activate', 'deactivate'} & {name for name, _ in graph.events}
    assert states(capsys)[-1]['state'] == 'failed'


def test_unconfirmed_deactivation_reports_failure_instead_of_success(graph, capsys):
    graph.scenario = 'deactivation_failure'
    assert WORKER.run(True, graph.stop) == 1
    feedback = states(capsys)
    assert feedback[-1]['state'] == 'failed'
    assert 'deactivation unconfirmed' in feedback[-1]['message']
    assert feedback[-1]['active'] is True


@pytest.mark.parametrize('scenario', ['lagging_translation', 'lagging_rotation', 'lag_then_follow'])
def test_measured_lag_slows_target_before_the_hard_guard_and_still_confirms_stop(graph, capsys, scenario):
    graph.scenario = scenario
    assert WORKER.run(True, graph.stop) == 0
    feedback = states(capsys)
    paired = [item for item in feedback if 'tracking_error' in item]
    assert any(item['target_scale'] < .9 for item in paired if item['active'])
    assert all(item['tracking_error'][0] < WORKER.TRACKING_LIMITS[0]
               and item['tracking_error'][1] < WORKER.TRACKING_LIMITS[1] for item in paired)
    assert graph.integrators[-1].velocity == [0.]*6
    assert feedback[-1]['state'] == 'stopped' and feedback[-1]['active'] is False
    assert 'target' in feedback[-1] and 'measured' in feedback[-1]
    if scenario == 'lag_then_follow':
        assert any(item['target_scale'] == 1. for item in paired
                   if item['active'] and item['token'] > graph.activation_time+2.)


def test_tracking_fault_reports_both_errors_and_preserves_final_paired_feedback(graph, capsys):
    graph.scenario = 'tracking_error'
    assert WORKER.run(True, graph.stop) == 1
    final = states(capsys)[-1]
    assert 'translation 31.00 mm (limit 30 mm)' in final['message']
    assert 'rotation 0.00 deg (limit 8.59 deg)' in final['message']
    assert final['tracking_error'] == pytest.approx([.031, 0.])
    assert 'target' in final and 'measured' in final and final['active'] is False


@pytest.mark.parametrize('scenario', ['fast_timeout', 'fast_eof', 'fast_freeze'])
def test_faster_translation_and_braking_with_measured_tcp_feedback(graph, capsys, scenario):
    graph.scenario = scenario
    assert WORKER.run(True, graph.stop) == 0
    samples = []
    for action, record in graph.events:
        if action == 'publish' and record[0] == '/clare/target_pose':
            message = record[1]
            stamp = message.header.stamp
            samples.append((stamp.sec+stamp.nanosec*1e-9, message.pose.position.x))
    speeds = [(x2-x1)/(t2-t1) for (t1, x1), (t2, x2) in zip(samples, samples[1:]) if t2 > t1]
    assert max(speeds) >= .075
    assert min(speeds) >= 0.
    assert 0 <= samples[-1][1]-graph.stop_x <= .024
    if scenario == 'fast_freeze':
        assert samples[-1][1]-graph.frozen_pose[0] < .03
    assert graph.integrators[-1].velocity == [0.]*6
    final = states(capsys)[-1]
    assert final['state'] == 'stopped' and not final['active']
    assert graph.target.state == 'inactive'
