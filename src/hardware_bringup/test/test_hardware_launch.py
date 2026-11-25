"""Resolve hardware launch scopes without starting cameras, trackers or Isaac."""
import importlib.util
import json
from pathlib import Path
import pytest

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, SetLaunchConfiguration
from launch.actions import PopEnvironment, PopLaunchConfigurations, PushEnvironment, PushLaunchConfigurations
from launch.substitutions import LaunchConfiguration
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters


PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hardware_launch", PACKAGE / "launch/hardware.launch.py")
LAUNCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCH)


def prepare_launch(monkeypatch, **overrides):
    monkeypatch.setattr(LAUNCH, "get_package_share_directory", lambda name: str(PACKAGE.parent / name))
    monkeypatch.setattr(LAUNCH, "get_package_prefix", lambda name: str(PACKAGE.parent / name))
    description = LAUNCH.generate_launch_description()
    context = LaunchContext()
    context.launch_configurations.update(overrides)
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    return context, description


def tracker_arguments(context, description):
    """Visit only the tracker include, preserving its actual scope and conditions."""
    group = [a for a in description.entities if isinstance(a, GroupAction)][1]
    included = []
    for action in group.execute(context):
        if isinstance(action, IncludeLaunchDescription):
            children = action.visit(context)
            if children is None:
                continue
            for child in children:
                if isinstance(child, SetLaunchConfiguration):
                    child.execute(context)
            included.append(dict(context.launch_configurations))
        else:
            assert isinstance(action, (PushEnvironment, PopEnvironment,
                                       PushLaunchConfigurations, PopLaunchConfigurations))
            action.execute(context)
    return included


def active_nodes(context, description):
    return [action.node_executable for action in description.entities
            if isinstance(action, Node) and action.condition.evaluate(context)]


def test_default_starts_camera_and_saved_tf_without_object_tracking(monkeypatch):
    context, description = prepare_launch(monkeypatch)
    camera = [a for a in description.entities if isinstance(a, GroupAction)][0]
    assert camera.condition.evaluate(context)
    assert active_nodes(context, description) == ['saved_extrinsics', 'robot_state_relay.py']
    assert tracker_arguments(context, description) == []
    assert context.launch_configurations['direct_ptc_tracker'] == 'false'
    assert LaunchConfiguration('rviz').perform(context) == 'true'


def test_no_hardware_calibration_or_camera_override_arguments(monkeypatch):
    _, description = prepare_launch(monkeypatch)
    arguments = {a.name for a in description.entities if isinstance(a, DeclareLaunchArgument)}
    assert not arguments.intersection({
        'recalibrate', 'calibration', 'board_reference', 'start_camera',
        'camera_x', 'camera_y', 'camera_yaw_deg',
    })
    includes = [a for a in description.entities if isinstance(a, IncludeLaunchDescription)]
    assert includes == []  # No calibration launch is included at the top level.


def test_static_mode_skips_camera_tf_and_tracker(monkeypatch):
    context, description = prepare_launch(monkeypatch, tracking='false')
    camera = [a for a in description.entities if isinstance(a, GroupAction)][0]
    assert not camera.condition.evaluate(context)
    assert active_nodes(context, description) == ['robot_state_relay.py']
    assert tracker_arguments(context, description) == []


@pytest.mark.parametrize('segmenter', ['sam', 'yolo'])
def test_f2g_uses_selected_backend_without_direct_tracker(monkeypatch, tmp_path, segmenter):
    interpreter = tmp_path / 'python'
    interpreter.touch()
    context, description = prepare_launch(monkeypatch, f2g='true', segmenter=segmenter,
                                          **{segmenter+'_python': str(interpreter)})
    for action in LAUNCH._validate_tracking(context):
        action.execute(context)
    assert context.launch_configurations['segmenter_python'] == str(interpreter)
    assert tracker_arguments(context, description) == []
    assert active_nodes(context, description) == [
        'saved_extrinsics', 'realsense_f2g.py', 'robot_state_relay.py',
    ]


def test_f2g_requires_real_camera_tracking(monkeypatch):
    context, _ = prepare_launch(monkeypatch, f2g='true', tracking='false')
    with pytest.raises(ValueError, match='tracking:=true'):
        LAUNCH._validate_tracking(context)


def test_joint_relay_is_enabled_by_default_and_can_be_disabled(monkeypatch):
    context, description = prepare_launch(monkeypatch)
    assert 'robot_state_relay.py' in active_nodes(context, description)
    assert context.launch_configurations['robot_host'] == 'robot@192.168.106.24'
    assert context.launch_configurations['robot_joint_topic'] == '/clare/joint_states'
    assert context.launch_configurations['robot_joint_prefix'] == 'clare_'
    context.launch_configurations['robot_state'] = 'false'
    assert active_nodes(context, description) == ['saved_extrinsics']


def test_direct_tracker_is_opt_in_and_uses_the_shared_camera(monkeypatch):
    context, description = prepare_launch(monkeypatch, direct_ptc_tracker='true')
    for action in LAUNCH._validate_tracking(context):
        action.execute(context)
    assert active_nodes(context, description) == ['saved_extrinsics', 'robot_state_relay.py']
    assert tracker_arguments(context, description)[0]['rviz'] == 'true'


@pytest.mark.parametrize('count', [1, 3, 10])
def test_shared_objects_reach_direct_tracker_and_isaac(monkeypatch, tmp_path, count):
    names = [f'object_{index}' for index in range(count)]
    config = tmp_path / 'objects.yaml'
    config.write_text('objects: '+json.dumps(names)+'\n')
    context, description = prepare_launch(monkeypatch, direct_ptc_tracker='true', objects_file=str(config))
    for action in LAUNCH._validate_tracking(context):
        action.execute(context)
    assert json.loads(context.launch_configurations['object_names_json']) == names
    assert len(json.loads(context.launch_configurations['object_colors_json'])) == count
    assert tracker_arguments(context, description)[0]['objects_file'] == str(config)


def test_invalid_object_config_fails_before_camera_start(monkeypatch, tmp_path):
    config = tmp_path / 'objects.yaml'
    config.write_text('objects: [apple, apple]\n')
    context, _ = prepare_launch(monkeypatch, objects_file=str(config))
    with pytest.raises(ValueError, match='unique names'):
        LAUNCH._validate_tracking(context)


def test_f2g_rviz_is_generated_for_the_same_objects(monkeypatch, tmp_path):
    import yaml
    config = tmp_path / 'objects.yaml'
    config.write_text('objects: [apple]\n')
    context, description = prepare_launch(monkeypatch, f2g='true', objects_file=str(config))
    actions = LAUNCH._f2g_rviz(context)
    rviz = next(action for action in actions if isinstance(action, Node))
    arguments = rviz._Node__arguments
    path = Path(arguments[-1])
    try:
        displays = yaml.safe_load(path.read_text())['Visualization Manager']['Displays']
        assert {d['Topic']['Value'] for d in displays if 'Topic' in d} == {
            '/object_tracker/apple/points', '/object_tracker/apple/centre_marker'}
    finally:
        path.unlink(missing_ok=True)


def test_two_pose_publishers_are_rejected_before_startup(monkeypatch):
    context, _ = prepare_launch(monkeypatch, direct_ptc_tracker='true', f2g='true')
    with pytest.raises(ValueError, match='Choose direct_ptc_tracker'):
        LAUNCH._validate_tracking(context)


def test_direct_tracker_requires_the_camera(monkeypatch):
    context, _ = prepare_launch(monkeypatch, direct_ptc_tracker='true', tracking='false')
    with pytest.raises(ValueError, match='tracking:=true'):
        LAUNCH._validate_tracking(context)


def selected_control_nodes(context, description):
    return [action for action in description.entities
            if isinstance(action, Node) and action.node_package == 'fr3_control'
            and action.condition.evaluate(context)]


def test_plain_launch_keeps_robot_control_disabled(monkeypatch):
    context, description = prepare_launch(monkeypatch)
    assert context.launch_configurations['control_type'] == 'none'
    assert context.launch_configurations['execute'] == 'false'
    assert selected_control_nodes(context, description) == []


@pytest.mark.parametrize('control_type,executable,terminate,kill', [
    ('joint', 'control_bridge.py', '40', '5'),
    ('velocity', 'twist_bridge.py', '20', '3'),
])
@pytest.mark.parametrize('execute', ['false', 'true'])
def test_exactly_one_control_node_receives_typed_execution_and_shared_destination(
        monkeypatch, control_type, executable, terminate, kill, execute):
    context, description = prepare_launch(monkeypatch, control_type=control_type,
        execute=execute, robot_host='robot@192.168.106.99', robot_container='test_deploy')
    LAUNCH._validate_tracking(context)
    controls = selected_control_nodes(context, description)
    assert len(controls) == 1
    node = controls[0]
    assert node.node_executable == executable
    parameters = list(evaluate_parameters(context, node._Node__parameters))
    assert parameters == [{'execute': execute == 'true',
        'remote_host': 'robot@192.168.106.99', 'container': 'test_deploy'}]
    assert type(parameters[0]['execute']) is bool
    assert perform_substitutions(context, node._ExecuteLocal__sigterm_timeout) == terminate
    assert perform_substitutions(context, node._ExecuteLocal__sigkill_timeout) == kill
    # A velocity timeout normally ends its node; the monitoring scene remains useful.
    assert node._ExecuteLocal__on_exit is None


@pytest.mark.parametrize('control_type', ['joint', 'velocity'])
def test_control_selection_is_independent_of_camera_and_joint_mirroring(monkeypatch, control_type):
    context, description = prepare_launch(monkeypatch, control_type=control_type,
                                          tracking='false', robot_state='false')
    LAUNCH._validate_tracking(context)
    assert len(selected_control_nodes(context, description)) == 1
    assert active_nodes(context, description) == [
        'control_bridge.py' if control_type == 'joint' else 'twist_bridge.py']


@pytest.mark.parametrize('control_type', ['joint', 'velocity'])
@pytest.mark.parametrize('tracker', ['direct', 'sam', 'yolo'])
def test_control_selection_coexists_with_each_object_tracking_mode(monkeypatch, tmp_path,
                                                                 control_type, tracker):
    options = {'control_type': control_type}
    if tracker == 'direct':
        options['direct_ptc_tracker'] = 'true'
    else:
        interpreter = tmp_path / 'python'
        interpreter.touch()
        options.update(f2g='true', segmenter=tracker, **{tracker+'_python': str(interpreter)})
    context, description = prepare_launch(monkeypatch, **options)
    for action in LAUNCH._validate_tracking(context):
        action.execute(context)
    assert len(selected_control_nodes(context, description)) == 1
    assert bool(tracker_arguments(context, description)) == (tracker == 'direct')


def test_execution_without_a_selected_controller_fails_before_startup(monkeypatch):
    context, description = prepare_launch(monkeypatch, execute='true')
    assert selected_control_nodes(context, description) == []
    with pytest.raises(ValueError, match='requires control_type:=joint or control_type:=velocity'):
        LAUNCH._validate_tracking(context)
