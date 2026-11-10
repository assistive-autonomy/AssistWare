"""Resolve localisation mode and shared object order without starting a node."""
import importlib.util
from pathlib import Path

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest


PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('localisation_launch', PACKAGE / 'launch/localisation.launch.py')
LAUNCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCH)


def resolve(monkeypatch, **overrides):
    monkeypatch.setattr(LAUNCH, 'get_package_share_directory', lambda _: str(PACKAGE.parent / 'fr3_isaac'))
    description = LAUNCH.generate_launch_description()
    context = LaunchContext()
    context.launch_configurations.update(overrides)
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    nodes = [action for action in description.entities if isinstance(action, Node)]
    assert len(nodes) == 1
    parameters = evaluate_parameters(context, nodes[0]._Node__parameters)[0]
    return parameters


@pytest.mark.parametrize('mode', ['sim', 'real'])
def test_mode_and_echo_reach_node_as_typed_parameters(monkeypatch, mode):
    parameters = resolve(monkeypatch, type=mode, echo='true')
    assert parameters['type'] == mode
    assert parameters['echo'] is True


def test_defaults_keep_simulation_quiet_and_order_matches_simulation_config(monkeypatch):
    parameters = resolve(monkeypatch)
    assert parameters['type'] == 'sim'
    assert parameters['echo'] is False
    assert list(parameters['object_names']) == [
        'plate', 'tea_infuser', 'blue_ceramic_plate', 'tea_cup',
        'release_tea_cup', 'release_tea_infuser']


def test_invalid_mode_is_rejected_before_starting_node(monkeypatch):
    with pytest.raises(RuntimeError, match='is not valid'):
        resolve(monkeypatch, type='hardware')
