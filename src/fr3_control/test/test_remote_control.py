"""No robot connections: command validation and controller ownership regressions."""
import ast
import importlib.util
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import threading
import types
import uuid
from types import SimpleNamespace

import pytest

PATH = Path(__file__).parents[1]/'scripts/remote_control.py'
SPEC = importlib.util.spec_from_file_location('remote_control_under_test', PATH)
REMOTE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REMOTE)
HOME = [0., -math.pi/4, 0., -3*math.pi/4, 0., math.pi/2, math.pi/4]


def payload():
    return dict(id='123:456', names=list(REMOTE.JOINTS), positions=HOME.copy(), duration=8.)


def test_import_is_inert_and_all_hardware_calls_are_below_execution_boundary():
    tree = ast.parse(PATH.read_text())
    for statement in tree.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            assert all(not alias.name.startswith(('rclpy', 'franka')) for alias in statement.names)
    assert 'if __name__' in PATH.read_text()


@pytest.mark.parametrize('flag', [None, '0\n', '1\n'])
def test_realtime_kernel_is_required_before_ros_or_controller_access(monkeypatch, capsys, flag):
    calls = []
    def read():
        if flag is None:
            raise FileNotFoundError('/sys/kernel/realtime')
        return flag
    def path(name):
        assert name == '/sys/kernel/realtime'
        return SimpleNamespace(read_text=read)
    monkeypatch.setattr(REMOTE, 'Path', path)
    monkeypatch.setattr(REMOTE.os, 'uname', lambda: SimpleNamespace(release='test-kernel'))
    monkeypatch.setattr(REMOTE, 'WORKER_LOCK', '\0assistware.test.'+uuid.uuid4().hex)
    monkeypatch.setattr(REMOTE, '_execute_locked', lambda *_: calls.append('ROS execution') or 0)
    assert REMOTE.execute(payload(), threading.Event()) == (0 if flag == '1\n' else 1)
    if flag == '1\n':
        assert calls == ['ROS execution']
    else:
        assert calls == []
        output = capsys.readouterr().out
        assert 'not PREEMPT_RT' in output and 'test-kernel' in output
        assert 'boot the installed RT kernel' in output


def test_command_is_canonical_without_changing_the_publishers_message():
    value = payload()
    value['names'].reverse()
    value['positions'].reverse()
    before = repr(value)
    result = REMOTE.validate(value, HOME, [0.]*7, .02)
    assert result['names'] == list(REMOTE.JOINTS)
    assert result['positions'] == HOME
    assert result['gripper'] is None
    assert repr(value) == before


@pytest.mark.parametrize('change', [
    lambda p: p.update(names=list(REMOTE.JOINTS[:-1])),
    lambda p: p.update(names=[REMOTE.JOINTS[0]]*7),
    lambda p: p.update(names=[None]+list(REMOTE.JOINTS[1:])),
    lambda p: p.update(positions=HOME[:-1]),
    lambda p: p['positions'].__setitem__(0, float('nan')),
    lambda p: p['positions'].__setitem__(0, float('inf')),
    lambda p: p['positions'].__setitem__(0, True),
    lambda p: p.update(duration=7.999),
    lambda p: p.update(duration=60.001),
    lambda p: p.update(duration=float('nan')),
    lambda p: p.update(duration=True),
    lambda p: p.update(gripper='grasp'),
    lambda p: p.update(gripper=False),
    lambda p: p.update(id=''),
    lambda p: p.update(torque=[1.]*7),
])
def test_malformed_commands_are_rejected_before_controller_access(change):
    value = payload()
    change(value)
    with pytest.raises(ValueError):
        REMOTE.validate(value, HOME, [0.]*7, .02)


@pytest.mark.parametrize('age', [.50001, -.05001, float('nan'), float('inf'), True])
def test_stale_future_or_invalid_feedback_is_rejected(age):
    with pytest.raises(ValueError, match='feedback'):
        REMOTE.validate(payload(), HOME, [0.]*7, age)


def test_moving_robot_large_step_and_joint_limit_are_rejected():
    with pytest.raises(ValueError, match='stationary'):
        REMOTE.validate(payload(), HOME, [.02001]+[0.]*6, .02)
    value = payload()
    value['positions'][0] = .50001
    with pytest.raises(ValueError, match='0.5 rad'):
        REMOTE.validate(value, HOME, [0.]*7, .02)
    value = payload()
    value['positions'][3] = REMOTE.UPPER[3]
    with pytest.raises(ValueError, match='limits'):
        REMOTE.validate(value, HOME, [0.]*7, .02)


@pytest.mark.parametrize('hand', [None, 'open', 'close'])
def test_discrete_gripper_is_optional_and_preserved(hand):
    value = payload()
    value['gripper'] = hand
    assert REMOTE.validate(value, HOME, [0.]*7, .02)['gripper'] == hand


def controller(name, state='inactive', command=False, kind='any'):
    return SimpleNamespace(name=name, state=state, type=kind,
        claimed_interfaces=['joint/effort'] if command and state == 'active' else [],
        required_command_interfaces=['joint/effort'] if command else [])


def impedance_controller(state='inactive'):
    value = controller(REMOTE.CONTROLLER, state, kind='crisp_controllers/CartesianController')
    value.required_command_interfaces = [name+'/effort' for name in REMOTE.JOINTS]
    value.claimed_interfaces = value.required_command_interfaces.copy() if state == 'active' else []
    return value


def impedance_parameters():
    return REMOTE.IMPEDANCE_PARAMETERS | REMOTE.WEIGHT_PARAMETERS


def test_broadcasters_are_preserved_and_other_command_owners_are_never_stolen():
    broadcaster = controller('joint_state_broadcaster', 'active')
    assert REMOTE.check_controllers([broadcaster]) is None
    with pytest.raises(RuntimeError, match='Another command controller is active'):
        REMOTE.check_controllers([broadcaster, controller('cartesian_impedance_controller', 'active', True)])
    target = impedance_controller('active')
    assert REMOTE.check_controllers([broadcaster, target]) is target
    with pytest.raises(RuntimeError, match='Unexpected'):
        REMOTE.check_controllers([controller(REMOTE.CONTROLLER)])


@pytest.mark.parametrize('state', ['inactive', 'active'])
def test_joint_only_impedance_configuration_accepts_exact_cooked_parameters(state):
    REMOTE.check_impedance_configuration(impedance_controller(state), impedance_parameters())


@pytest.mark.parametrize('change', [
    lambda c: setattr(c, 'state', 'unconfigured'),
    lambda c: setattr(c, 'required_command_interfaces', [name+'/position' for name in REMOTE.JOINTS]),
    lambda c: setattr(c, 'required_command_interfaces', [REMOTE.JOINTS[0]+'/effort']*7),
    lambda c: setattr(c, 'claimed_interfaces', [REMOTE.JOINTS[0]+'/effort']),
])
def test_wrong_or_partially_claimed_impedance_interfaces_are_rejected(change):
    target = impedance_controller()
    change(target)
    with pytest.raises(RuntimeError, match='seven effort interfaces'):
        REMOTE.check_impedance_configuration(target, impedance_parameters())


@pytest.mark.parametrize('name,value', [
    ('joints', list(REMOTE.JOINTS)[::-1]),
    ('nullspace.projector_type', 'kinematic'),
    ('nullspace.stiffness', 1.),
    ('nullspace.damping', -1.),
    ('nullspace.max_tau', 10.),
    ('limit_torques', False),
    ('max_delta_tau', 1.),
    ('use_gravity_compensation', True),
    ('stop_commands', True),
    ('noise.add_random_noise', True),
    ('task.k_pos_x', 1.),
    ('task.d_rot_z', 1.),
    ('nullspace.weights.clare_fr3_joint7.value', 1.),
])
def test_unexpected_impedance_parameters_are_rejected(name,value):
    parameters = impedance_parameters()
    parameters[name] = value
    with pytest.raises(RuntimeError, match='parameter'):
        REMOTE.check_impedance_configuration(impedance_controller(), parameters)


def test_only_weight_mismatch_can_be_accepted_for_inactive_runtime_repair():
    parameters = REMOTE.IMPEDANCE_PARAMETERS | {key: 1. for key in REMOTE.WEIGHT_PARAMETERS}
    REMOTE.check_impedance_configuration(impedance_controller(), parameters, check_weights=False)
    with pytest.raises(RuntimeError, match='weights'):
        REMOTE.check_impedance_configuration(impedance_controller(), parameters)
    parameters['limit_torques'] = False
    with pytest.raises(RuntimeError, match='limit_torques'):
        REMOTE.check_impedance_configuration(impedance_controller(), parameters, check_weights=False)


def test_quintic_interpolation_clamps_endpoints_and_stays_within_validated_path():
    target = HOME.copy()
    target[0] += .5
    assert REMOTE.interpolate(HOME, target, -1., 8.) == HOME
    assert REMOTE.interpolate(HOME, target, 0., 8.) == HOME
    assert REMOTE.interpolate(HOME, target, 8., 8.) == target
    assert REMOTE.interpolate(HOME, target, 9., 8.) == target
    points = [REMOTE.interpolate(HOME, target, index*.01, 8.) for index in range(801)]
    assert all(a[0] <= b[0] for a,b in zip(points, points[1:]))
    assert all(point[1:] == HOME[1:] for point in points)
    velocity = [(b[0]-a[0])/.01 for a,b in zip(points, points[1:])]
    acceleration = [(b-a)/.01 for a,b in zip(velocity, velocity[1:])]
    jerk = [(b-a)/.01 for a,b in zip(acceleration, acceleration[1:])]
    assert max(map(abs, velocity)) <= .15
    assert max(map(abs, acceleration)) <= .3
    assert max(map(abs, jerk)) <= 1.
    assert abs(velocity[0]) < 1e-5 and abs(velocity[-1]) < 1e-5


def test_worker_can_exit_with_stdin_reader_still_waiting_without_buffer_lock():
    script = """
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location('worker', sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker.execute = lambda *_: (time.sleep(.15) or 0)
sys.argv = ['worker', '{}']
raise SystemExit(worker.main())
"""
    process = subprocess.Popen([sys.executable, '-c', script, str(PATH)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        # Keep stdin open through interpreter shutdown to reproduce the old bug.
        assert process.wait(timeout=3.) == 0
        assert not process.stderr.read()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        process.stdout.close()
        process.stderr.close()


@pytest.fixture
def ros(monkeypatch):
    """In-memory CRISP graph. Publishers only update Python lists; no robot I/O."""
    state = SimpleNamespace(events=[], scenario='success', stop=threading.Event(), tick=0., spins=0,
        q=HOME.copy(), dq=[0.]*7, reference=HOME.copy(), fingers=[.02,.02], subscriptions=[],
        sent_uuids=[], publications=[], parameters=impedance_parameters(), node=None)
    monkeypatch.setattr(REMOTE, 'WORKER_LOCK', '\0assistware.test.'+uuid.uuid4().hex)
    monkeypatch.setattr(REMOTE, 'require_realtime', lambda: None)
    state.target = impedance_controller()
    state.controllers = [controller('joint_state_broadcaster', 'active'), state.target]
    class Future:
        def __init__(self, value, ready=lambda: True):
            self.value,self.ready=value,ready
        def done(self):return self.ready()
        def result(self):
            if isinstance(self.value,Exception):raise self.value
            return self.value
    def header(stamp):
        seconds,nanoseconds=divmod(round(stamp*1e9),10**9)
        return SimpleNamespace(stamp=SimpleNamespace(sec=seconds,nanosec=nanoseconds))
    def refresh():
        for topic,callback in state.subscriptions:
            hand='franka_gripper' in topic
            stale=state.scenario=='stale' or (state.scenario=='post_stop_stale' and any(n=='deactivate' for n,_ in state.events)) or (state.scenario=='dropout' and state.target.state=='active' and len(state.publications)>20)
            q=state.fingers.copy() if hand else state.q.copy()
            dq=[0.]*2 if hand else state.dq.copy()
            if not hand and state.target.state=='active' and len(state.publications)>20:
                if state.scenario=='overspeed':dq[0]=.201
                if state.scenario=='tracking_error':q[0]+=.06
                if state.scenario=='arrival_error':q[0]+=.0101
            stamp=99. if stale else 100.+state.tick
            if not hand and state.scenario=='repeated_arrival_stamp' and state.target.state=='active' and state.reference[0]>=.1-1e-12:
                state.frozen_stamp=getattr(state,'frozen_stamp',stamp)
                stamp=state.frozen_stamp
            callback(SimpleNamespace(name=['fr3_finger_joint1','fr3_finger_joint2'] if hand else list(REMOTE.JOINTS),
                position=q,velocity=dq,header=header(stamp)))
    def advance(seconds):
        state.tick+=max(.001,seconds)
        state.spins+=1
        if state.scenario=='cancel_stream' and state.target.state=='active' and len(state.publications)>20:state.stop.set()
        refresh()
    class Node:
        def create_subscription(self,kind,topic,callback,qos):
            state.subscriptions.append((topic,callback));refresh()
        def create_publisher(self,kind,topic,qos):
            def publish(message):
                state.events.append(('publish' if topic==REMOTE.TARGET_TOPIC else 'wrench',message))
                if topic==REMOTE.TARGET_TOPIC:
                    state.publications.append((state.tick,message))
                    state.reference=list(message.position)
                    if state.target.state=='active':
                        state.q=state.reference.copy()
                    refresh()
            return SimpleNamespace(publish=publish,wait_for_all_acked=lambda *a,**kw: state.scenario!='ack_failure',
                                   get_subscription_count=lambda: 3)
        def count_publishers(self,topic):
            count=0 if topic.endswith('/target_pose') else 1
            if (state.scenario=='foreign_publisher' or (state.scenario=='publisher_intrusion' and len(state.publications)>20)) and topic==REMOTE.TARGET_TOPIC:count+=1
            return count
        def get_clock(self):
            def now():
                return SimpleNamespace(nanoseconds=round((100.+state.tick)*1e9),
                    to_msg=lambda: header(100.+state.tick).stamp)
            return SimpleNamespace(now=now)
        def create_client(self,kind,name):
            def call(request):
                if name.endswith('list_controllers'):
                    return Future(SimpleNamespace(controller=state.controllers))
                if name.endswith('get_parameters'):
                    state.events.append(('parameters',request.names))
                    return Future(SimpleNamespace(values=[SimpleNamespace(value=state.parameters.get(key)) for key in request.names]))
                if name.endswith('set_parameters_atomically'):
                    state.events.append(('set_parameters',request.parameters))
                    okay=state.scenario!='parameter_rejection'
                    if okay:
                        for param in request.parameters:state.parameters[param.name]=param.value
                    if state.scenario=='bad_parameter_readback':
                        state.parameters[next(iter(REMOTE.WEIGHT_PARAMETERS))]=1.
                    return Future(SimpleNamespace(result=SimpleNamespace(successful=okay,reason='' if okay else 'rejected')))
                if name.endswith('switch_controller'):
                    activate=getattr(request,'activate_controllers',[])
                    deactivate=getattr(request,'deactivate_controllers',[])
                    state.events.append(('activate' if activate else 'deactivate',request))
                    if activate:
                        state.target.state='active'
                        state.q=state.reference.copy()  # Simulate consumption of an inactive controller's buffered target.
                        state.target.claimed_interfaces=state.target.required_command_interfaces.copy()
                        if state.scenario=='wrong_activation_claim':state.target.claimed_interfaces[0]='clare_fr3_joint1/position'
                    if deactivate and state.scenario!='deactivation_failure':
                        state.target.state='inactive';state.target.claimed_interfaces=[]
                    return Future(SimpleNamespace(ok=state.scenario!='deactivation_failure' or not deactivate))
                if name.endswith('/_action/cancel_goal'):
                    state.events.append(('cancel_uuid',request.goal_info.goal_id))
                    return Future(SimpleNamespace(goals_canceling=[request.goal_info]))
                raise AssertionError('Unexpected service '+name)
            return SimpleNamespace(wait_for_service=lambda timeout_sec: True,call_async=call)
        def destroy_node(self):state.events.append(('destroy',None))
    class Executor:
        def add_node(self,node):state.node=node;state.events.append(('executor_add',None))
        def spin_once(self,timeout_sec):advance(timeout_sec)
        def shutdown(self,timeout_sec):state.events.append(('executor_shutdown',None))
    move_type=SimpleNamespace(Goal=SimpleNamespace)
    class ActionClient:
        def __init__(self,node,kind,name):assert kind is move_type;self.name=name
        def wait_for_server(self,timeout_sec):return True
        def send_goal_async(self,goal,goal_uuid):
            before=state.spins
            state.events.append(('hand_goal',goal));state.sent_uuids.append(goal_uuid)
            if state.scenario=='lost_acceptance':return Future(None,lambda: False)
            if state.scenario=='acceptance_none':return Future(None)
            if state.scenario=='acceptance_exception':return Future(RuntimeError('acceptance transport failed'))
            result=SimpleNamespace(status=4,result=SimpleNamespace(success=True,error=''))
            result_future=Future(result)
            if state.scenario.startswith('result_none'):result_future.value=None
            elif state.scenario.startswith('result_exception'):result_future.value=RuntimeError('transport failed')
            if state.scenario=='cancel_acceptance':
                result_future.ready=lambda: result.status==5
                def ready():
                    if state.spins>before:state.stop.set();return True
                    return False
            else:
                ready=lambda: True
                if state.scenario=='gripper_failure':result.result.success=False;result.result.error='obstructed'
                elif state.scenario!='gripper_no_arrival':state.fingers=[goal.width/2]*2
                refresh()
            if state.scenario in ('delayed_abort','terminal_result_timeout'):
                result.status=6;result.result.error='Gripper aborted'
            if state.scenario in ('delayed_success','delayed_abort','terminal_result_timeout'):
                result_future.ready=lambda: False
            cancel_at=[]
            def cancel():
                state.events.append(('cancel_owned',goal_uuid));state.cancel_spins=state.spins
                if state.scenario.endswith('_delayed_cancel'):cancel_at.append(state.spins)
                else:result.status=5
                return Future(SimpleNamespace(goals_canceling=[goal_uuid]))
            class GoalHandle:
                accepted=state.scenario!='reject_gripper'
                requests=0
                @property
                def status(self):
                    if cancel_at and state.spins>cancel_at[0]:result.status=5
                    if state.scenario=='instant_result_only':return 2
                    if state.scenario=='cancel_acceptance' and result.status!=5:return 2
                    if state.scenario.startswith(('result_none','result_exception')) and result.status!=5:return 2
                    if state.scenario in ('delayed_success','delayed_abort','terminal_result_timeout') and state.spins-before<3:return 2
                    return result.status
                def get_result_async(self):
                    self.requests+=1;state.events.append(('result_request',(self.requests,self.status)))
                    if self.requests>1 and state.scenario in ('delayed_success','delayed_abort'):return Future(result)
                    return result_future
                def cancel_goal_async(self):return cancel()
            return Future(GoalHandle(),ready)
    class Parameter:
        def __init__(self,name,value):self.name,self.value=name,value
        def to_parameter_msg(self):return self
    class WrenchStamped:
        def __init__(self):
            self.wrench=SimpleNamespace(force=SimpleNamespace(x=0.,y=0.,z=0.),torque=SimpleNamespace(x=0.,y=0.,z=0.))
    class SwitchRequest:
        STRICT=2
        def __init__(self):self.activate_controllers=[];self.deactivate_controllers=[]
    def module(name,**attributes):
        value=types.ModuleType(name);value.__dict__.update(attributes);monkeypatch.setitem(sys.modules,name,value)
    module('rclpy',init=lambda **kw: None,create_node=lambda name: Node(),ok=lambda:True,try_shutdown=lambda:None)
    module('rclpy.action',ActionClient=ActionClient)
    module('rclpy.duration',Duration=SimpleNamespace)
    module('rclpy.executors',SingleThreadedExecutor=Executor)
    module('rclpy.parameter',Parameter=Parameter,parameter_value_to_python=lambda value:value.value)
    module('rclpy.qos',qos_profile_sensor_data=object())
    module('rclpy.signals',SignalHandlerOptions=SimpleNamespace(NO=0))
    module('action_msgs.msg',GoalStatus=SimpleNamespace(STATUS_SUCCEEDED=4))
    module('action_msgs.srv',CancelGoal=SimpleNamespace(Request=lambda: SimpleNamespace(goal_info=SimpleNamespace(goal_id=None))))
    module('builtin_interfaces.msg',Duration=SimpleNamespace)
    module('controller_manager_msgs.srv',ListControllers=SimpleNamespace(Request=SimpleNamespace),SwitchController=SimpleNamespace(Request=SwitchRequest))
    module('rcl_interfaces.srv',GetParameters=SimpleNamespace(Request=SimpleNamespace),SetParametersAtomically=SimpleNamespace(Request=SimpleNamespace))
    module('franka_msgs.action',Move=move_type)
    module('geometry_msgs.msg',WrenchStamped=WrenchStamped)
    module('sensor_msgs.msg',JointState=SimpleNamespace)
    module('unique_identifier_msgs.msg',UUID=SimpleNamespace)
    monkeypatch.setattr(REMOTE.time,'monotonic',lambda:state.tick)
    monkeypatch.setattr(REMOTE.time,'sleep',advance)
    def forbidden_process(*a,**kw):raise AssertionError('Tests must not start real processes')
    monkeypatch.setattr(subprocess,'Popen',forbidden_process)
    return state


def test_streamed_crisp_motion_seeds_buffers_and_only_then_moves_hand(ros,capsys):
    value=payload();value['positions'][0]=.1;value['gripper']='open'
    ros.reference[0]=.5  # Old buffered command must be overwritten before activation.
    assert REMOTE.execute(value,ros.stop)==0
    names=[name for name,_ in ros.events]
    activation=names.index('activate')
    before=ros.events[:activation]
    seeds=[message for name,message in before if name=='publish']
    assert len(seeds)>=10 and all(list(message.position)==HOME for message in seeds)
    wrenches=[message.wrench for name,message in before if name=='wrench']
    assert len(wrenches)>=10
    assert all((w.force.x,w.force.y,w.force.z,w.torque.x,w.torque.y,w.torque.z)==(0.,)*6 for w in wrenches)
    assert names.index('parameters')<activation<names.index('hand_goal')<names.index('deactivate')
    assert ros.target.state=='inactive' and not ros.target.claimed_interfaces
    assert all(m.name==list(REMOTE.JOINTS) and m.velocity==[0.]*7 and len(m.position)==7 for _,m in ros.publications)
    assert ros.publications[-1][1].position==value['positions']
    streamed=[m.position[0] for _,m in ros.publications]
    assert all(a<=b+1e-12 for a,b in zip(streamed,streamed[1:]))
    assert max(b-a for a,b in zip(streamed,streamed[1:]))<.002
    assert '"status": "succeeded"' in capsys.readouterr().out


def test_consecutive_open_close_commands_both_leave_controller_inactive(ros,capsys):
    value=payload();value['positions'][0]=.05
    for hand in ('open','close'):
        value['gripper']=hand
        assert REMOTE.execute(value,ros.stop)==0
        assert ros.target.state=='inactive' and not ros.target.claimed_interfaces
    assert [goal.width for name,goal in ros.events if name=='hand_goal']==[.08,0.]
    assert [name for name,_ in ros.events].count('activate')==2
    assert [name for name,_ in ros.events].count('deactivate')==2
    assert capsys.readouterr().out.count('"status": "succeeded"')==2


def test_inactive_cooked_weight_repair_changes_only_seven_prefixed_parameters(ros,capsys):
    ros.parameters.update({name:1. for name in REMOTE.WEIGHT_PARAMETERS})
    assert REMOTE.execute(payload(),ros.stop)==0
    updates=[p for name,params in ros.events if name=='set_parameters' for p in params]
    assert {p.name:p.value for p in updates}==REMOTE.WEIGHT_PARAMETERS
    names=[name for name,_ in ros.events]
    index=names.index('set_parameters')
    assert 'parameters' in names[index+1:names.index('activate')]
    capsys.readouterr()


@pytest.mark.parametrize('scenario',['parameter_rejection','bad_parameter_readback'])
def test_parameter_repair_must_be_acknowledged_and_read_back_before_activation(ros,capsys,scenario):
    ros.scenario=scenario;ros.parameters.update({name:1. for name in REMOTE.WEIGHT_PARAMETERS})
    assert REMOTE.execute(payload(),ros.stop)==1
    assert 'activate' not in [name for name,_ in ros.events]
    assert not ros.publications
    assert '"status": "failed"' in capsys.readouterr().out


@pytest.mark.parametrize('kind',['active','missing','wrong_configuration','foreign_owner'])
def test_preexisting_or_incompatible_controllers_are_not_taken_over(ros,capsys,kind):
    if kind=='active':
        ros.target.state='active';ros.target.claimed_interfaces=ros.target.required_command_interfaces.copy()
    elif kind=='missing':ros.controllers.remove(ros.target)
    elif kind=='wrong_configuration':ros.parameters['task.k_pos_x']=400.
    else:ros.controllers.append(controller('another_controller','active',True))
    assert REMOTE.execute(payload(),ros.stop)==1
    assert not {'activate','deactivate','set_parameters','publish','hand_goal'}&{name for name,_ in ros.events}
    assert '"status": "failed"' in capsys.readouterr().out


@pytest.mark.parametrize('scenario',['stale','foreign_publisher','ack_failure'])
def test_failed_feedback_exclusivity_or_seed_ack_never_activates_arm(ros,capsys,scenario):
    ros.scenario=scenario
    assert REMOTE.execute(payload(),ros.stop)==1
    assert not {'activate','hand_goal'}&{name for name,_ in ros.events}
    assert '"status": "failed"' in capsys.readouterr().out


@pytest.mark.parametrize('scenario',['dropout','overspeed','tracking_error','publisher_intrusion','wrong_activation_claim','arrival_error'])
def test_feedback_tracking_and_ownership_failures_deactivate_before_reporting(ros,capsys,scenario):
    ros.scenario=scenario
    value=payload();value['positions'][0]=.1;value['gripper']='close'
    assert REMOTE.execute(value,ros.stop)==1
    names=[name for name,_ in ros.events]
    assert 'activate' in names and 'deactivate' in names and 'hand_goal' not in names
    assert ros.target.state=='inactive' and not ros.target.claimed_interfaces
    out=capsys.readouterr().out
    assert '"status": "failed"' in out and '"status": "succeeded"' not in out


def test_cancel_during_stream_stops_and_deactivates_only_owned_arm(ros,capsys):
    ros.scenario='cancel_stream'
    value=payload();value['positions'][0]=.1;value['gripper']='close'
    assert REMOTE.execute(value,ros.stop)==1
    assert ros.stop.is_set() and ros.target.state=='inactive'
    request=next(v for name,v in ros.events if name=='deactivate')
    assert request.deactivate_controllers==[REMOTE.CONTROLLER] and not request.activate_controllers
    assert 'hand_goal' not in [name for name,_ in ros.events]
    assert '"status": "canceled"' in capsys.readouterr().out


def test_unconfirmed_deactivation_never_reports_success(ros,capsys):
    ros.scenario='deactivation_failure'
    assert REMOTE.execute(payload(),ros.stop)==1
    out=capsys.readouterr().out
    assert '"status": "failed"' in out and 'deactivation' in out
    assert '"status": "succeeded"' not in out


@pytest.mark.parametrize('scenario',['gripper_failure','gripper_no_arrival','reject_gripper'])
def test_hand_failure_never_reports_success_and_stops_arm(ros,capsys,scenario):
    ros.scenario=scenario;value=payload();value['gripper']='close'
    assert REMOTE.execute(value,ros.stop)==1
    assert ros.target.state=='inactive'
    out=capsys.readouterr().out
    assert '"status": "failed"' in out and '"status": "succeeded"' not in out


def test_eof_during_hand_acceptance_cancels_only_owned_goal_and_stops_arm(ros,capsys):
    ros.scenario='cancel_acceptance';value=payload();value['gripper']='close'
    assert REMOTE.execute(value,ros.stop)==1
    names=[name for name,_ in ros.events]
    assert names.count('cancel_owned')==1 and 'deactivate' in names
    assert ros.target.state=='inactive'
    assert '"status": "canceled"' in capsys.readouterr().out


@pytest.mark.parametrize('scenario',['lost_acceptance','acceptance_none','acceptance_exception'])
def test_lost_or_invalid_hand_acceptance_cancels_exact_uuid_without_replay(ros,capsys,scenario):
    ros.scenario=scenario;value=payload();value['gripper']='close'
    assert REMOTE.execute(value,ros.stop)==1
    names=[name for name,_ in ros.events]
    assert names.count('hand_goal')==1 and names.count('cancel_uuid')==1
    goal_id=next(v for name,v in ros.events if name=='cancel_uuid')
    assert goal_id.uuid==ros.sent_uuids[0].uuid and len(goal_id.uuid)==16 and any(goal_id.uuid)
    assert ros.target.state=='inactive'
    out=capsys.readouterr().out
    assert 'completion unconfirmed' in out and '"status": "failed"' in out


@pytest.mark.parametrize('scenario,expected',[('delayed_success',0),('delayed_abort',1)])
def test_terminal_hand_status_requeries_result_without_replaying(ros,capsys,scenario,expected):
    ros.scenario=scenario;value=payload();value['gripper']='open'
    assert REMOTE.execute(value,ros.stop)==expected
    names=[name for name,_ in ros.events]
    assert names.count('hand_goal')==1 and names.count('result_request')==2
    assert 'cancel_owned' not in names and ros.target.state=='inactive'
    out=capsys.readouterr().out
    assert ('"status": "succeeded"' if expected==0 else 'Gripper aborted') in out


def test_hand_result_without_terminal_status_is_accepted(ros,capsys):
    ros.scenario='instant_result_only';value=payload();value['gripper']='open'
    assert REMOTE.execute(value,ros.stop)==0
    assert [name for name,_ in ros.events].count('result_request')==1
    assert ros.target.state=='inactive' and '"status": "succeeded"' in capsys.readouterr().out


def test_unavailable_terminal_hand_result_does_not_cancel_completed_hand(ros,capsys):
    ros.scenario='terminal_result_timeout';value=payload();value['gripper']='open'
    assert REMOTE.execute(value,ros.stop)==1
    assert 'cancel_owned' not in [name for name,_ in ros.events]
    assert ros.target.state=='inactive'
    assert '/clare/franka_gripper/move result timed out' in capsys.readouterr().out


@pytest.mark.parametrize('scenario',['result_none','result_exception','result_none_delayed_cancel','result_exception_delayed_cancel'])
def test_broken_hand_result_does_not_skip_owned_cancellation_or_arm_stop(ros,capsys,scenario):
    ros.scenario=scenario;value=payload();value['gripper']='open'
    assert REMOTE.execute(value,ros.stop)==1
    assert [name for name,_ in ros.events].count('cancel_owned')==1 and ros.target.state=='inactive'
    out=capsys.readouterr().out
    assert 'no valid terminal result' in out and '"status": "failed"' in out
    if scenario.endswith('_delayed_cancel'):assert ros.spins>ros.cancel_spins


def test_concurrent_worker_is_rejected_before_ros_or_controller_access(ros,capsys):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as lease:
        lease.bind(REMOTE.WORKER_LOCK)
        assert REMOTE.execute(payload(),ros.stop)==1
        assert not ros.events
    assert 'Another robot command worker is active' in capsys.readouterr().out


def test_repeated_goal_measurement_cannot_satisfy_stable_arrival(ros,capsys):
    ros.scenario='repeated_arrival_stamp'
    value=payload();value['positions'][0]=.1;value['gripper']='close'
    assert REMOTE.execute(value,ros.stop)==1
    assert 'hand_goal' not in [name for name,_ in ros.events]
    assert ros.target.state=='inactive'
    out=capsys.readouterr().out
    assert '"status": "failed"' in out and '"status": "succeeded"' not in out


def test_deactivation_without_fresh_post_stop_measurements_is_unconfirmed(ros,capsys):
    ros.scenario='post_stop_stale'
    assert REMOTE.execute(payload(),ros.stop)==1
    assert ros.target.state=='inactive'
    out=capsys.readouterr().out
    assert '"status": "failed"' in out and '"status": "succeeded"' not in out
