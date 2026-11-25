"""Inspect manual tracker launch wiring without starting hardware or windows."""
import importlib.util
from pathlib import Path

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters


PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('tracking_launch', PACKAGE / 'launch/tracking.launch.py')
LAUNCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCH)


def description(monkeypatch):
    monkeypatch.setattr(LAUNCH, 'get_package_share_directory', lambda _: str(PACKAGE))
    launch = LAUNCH.generate_launch_description()
    context = LaunchContext()
    for action in launch.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    return launch, context


def test_one_tracker_serves_both_objects_without_model_arguments(monkeypatch):
    launch, context = description(monkeypatch)
    arguments = {a.name for a in launch.entities if isinstance(a, DeclareLaunchArgument)}
    assert arguments == {'rviz', 'objects_file'}
    trackers = [a for a in launch.entities
                if isinstance(a, Node) and a.node_package == 'realsense_object_tracker']
    assert len(trackers) == 1
    node = trackers[0]
    node._perform_substitutions(context)
    assert node.node_name.endswith('/object_tracker')
    assert list(evaluate_parameters(context, node._Node__parameters)) == [
        PACKAGE / 'config/tracker.yaml', {'objects_file': str(PACKAGE / 'config/objects.yaml')}]
    assert node.node_executable == 'tracker'
    assert node.condition is None


def test_rviz_is_optional_without_disabling_tracking(monkeypatch):
    launch, context = description(monkeypatch)
    rviz = next(a for a in launch.entities if isinstance(a, Node) and a.node_package == 'rviz2')
    assert rviz.condition.evaluate(context)
    context.launch_configurations['rviz'] = 'false'
    assert not rviz.condition.evaluate(context)
    tracker = next(a for a in launch.entities
                   if isinstance(a, Node) and a.node_package == 'realsense_object_tracker')
    assert tracker.condition is None
