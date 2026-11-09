"""A world frame must have one camera-calibration publisher at a time."""
import importlib.util
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node


SPEC = importlib.util.spec_from_file_location(
    'world_launch', Path(__file__).parents[1] / 'launch/world_cloud.launch.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize('mode,auto,expected', [
    ('board', 'true', ['board_tf']), ('board', 'false', ['board_tf']),
    ('table', 'true', ['auto_table_tf']), ('table', 'false', []),
])
def test_calibration_publishers_are_mutually_exclusive(mode, auto, expected):
    context = LaunchContext()
    context.launch_configurations.update(calibration=mode, auto_level=auto)
    description = MODULE.generate_launch_description()
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    enabled = [action.node_executable for action in description.entities
               if isinstance(action, Node) and action.node_executable in ('board_tf', 'auto_table_tf')
               and action.condition.evaluate(context)]
    assert enabled == expected
    assert len(MODULE.manual_publisher(context)) == (1 if mode == 'table' and auto == 'false' else 0)
