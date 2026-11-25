"""The calibration command always starts a camera and calibration, with no options."""
import importlib.util
from pathlib import Path

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

from realsense_Extrinsics_calibraion.launch_support import camera_driver

SPEC = importlib.util.spec_from_file_location(
    'calibration_launch', Path(__file__).parents[1] / 'launch/calibration.launch.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_calibration_launch_has_no_arguments(monkeypatch):
    monkeypatch.setattr(MODULE, 'get_package_share_directory',
                        lambda _: str(Path(__file__).parents[1]))
    description = MODULE.generate_launch_description()
    assert not any(isinstance(a, DeclareLaunchArgument) for a in description.entities)
    nodes = [a for a in description.entities if isinstance(a, Node)]
    assert [a.node_executable for a in nodes] == ['board_tf', 'rviz2']
    assert all(a.condition is None for a in nodes)
    camera = next(a for a in description.entities if isinstance(a, OpaqueFunction))
    assert len(camera.execute(LaunchContext())) == 1


def test_camera_settings_match_between_workflows():
    # Both launches call this same helper; no optional camera mode or manual TF.
    group = camera_driver()
    actions = group.execute(LaunchContext())
    include = next(a for a in actions if hasattr(a, 'launch_arguments'))
    settings = dict(include.launch_arguments)
    assert settings['align_depth.enable'] == 'true'
    assert settings['publish_tf'] == 'true'
    assert settings['pointcloud.enable'] == 'true'
    assert settings['camera_namespace'] == 'camera'
