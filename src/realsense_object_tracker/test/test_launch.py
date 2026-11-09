"""Check launch wiring without starting processes, camera subscriptions or CUDA."""
import importlib.util
from pathlib import Path
import sys

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.substitutions import TextSubstitution
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters


PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('tracking_launch', PACKAGE/'launch/tracking.launch.py')
LAUNCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCH)


def launch_context(tmp_path, target):
    cup = tmp_path/'cup.pt'
    infuser = tmp_path/'infuser.pt'
    cup.touch()
    infuser.touch()
    context = LaunchContext()
    context.launch_configurations.update({
        'target': target, 'cup_weights': str(cup), 'infuser_weights': str(infuser),
        'python': sys.executable, 'params': str(PACKAGE/'config/tracker.yaml'),
        'infuser_class': 'tea_infuser', 'rviz': 'false',
    })
    return context


def inspect_node(node, context):
    # Perform substitutions only: this prepares node names and parameter files,
    # but does not call execute() or launch any process.
    node._perform_substitutions(context)
    params = evaluate_parameters(context, node._Node__parameters or [])
    overrides = next((value for value in params if isinstance(value, dict)), {})
    return node.node_name, node.expanded_node_namespace, overrides


def literal_arguments(node):
    return [''.join(item.text for item in part if isinstance(item, TextSubstitution))
            for part in node.cmd]


def test_default_is_simultaneous(monkeypatch):
    monkeypatch.setattr(LAUNCH, 'get_package_share_directory', lambda name: str(PACKAGE))
    description = LAUNCH.generate_launch_description()
    target = next(action for action in description.entities
                  if isinstance(action, DeclareLaunchArgument) and action.name == 'target')
    assert perform_substitutions(LaunchContext(), target.default_value) == 'both'


def test_both_separates_namespaces_and_target_parameters(tmp_path):
    context = launch_context(tmp_path, 'both')
    actions = LAUNCH.start_tracking(context, PACKAGE)
    trackers = [action for action in actions
                if isinstance(action, Node) and action.node_package == 'realsense_object_tracker']
    assert len(trackers) == 2
    for node, target in zip(trackers, ('tea_cup', 'tea_infuser')):
        name, namespace, parameters = inspect_node(node, context)
        assert name == '/object_tracker/'+target
        assert namespace == '/object_tracker'
        assert parameters['target'] == target
        assert parameters['infuser_class'] == 'tea_infuser'
    assert sum(isinstance(action, RegisterEventHandler) for action in actions) == 2
    rviz = next(action for action in actions if isinstance(action, Node) and action.node_package == 'rviz2')
    assert str(PACKAGE/'rviz/tracking.rviz') in literal_arguments(rviz)


@pytest.mark.parametrize('target', ['tea_cup', 'tea_infuser'])
def test_single_keeps_legacy_topics_and_selects_single_rviz(tmp_path, target):
    context = launch_context(tmp_path, target)
    actions = LAUNCH.start_tracking(context, PACKAGE)
    trackers = [action for action in actions
                if isinstance(action, Node) and action.node_package == 'realsense_object_tracker']
    assert len(trackers) == 1
    name, namespace, parameters = inspect_node(trackers[0], context)
    assert name == '/object_tracker'
    assert namespace in ('', '/')
    assert parameters['target'] == target
    rviz = next(action for action in actions if isinstance(action, Node) and action.node_package == 'rviz2')
    assert str(PACKAGE/'rviz/tracking_single.rviz') in literal_arguments(rviz)


def test_both_rejects_missing_infuser_before_creating_processes(tmp_path):
    context = launch_context(tmp_path, 'both')
    Path(context.launch_configurations['infuser_weights']).unlink()
    with pytest.raises(ValueError, match='does not exist'):
        LAUNCH.start_tracking(context, PACKAGE)
