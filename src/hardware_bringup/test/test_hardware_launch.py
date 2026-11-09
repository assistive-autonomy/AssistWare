"""Resolve real launch scopes without starting cameras, trackers or Isaac."""
import importlib.util
from pathlib import Path

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, SetLaunchConfiguration
from launch.actions import PopEnvironment, PopLaunchConfigurations, PushEnvironment, PushLaunchConfigurations
from launch.substitutions import LaunchConfiguration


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
    groups = [action for action in description.entities if isinstance(action, GroupAction)]
    assert len(groups) == 2
    return context, groups


def resolve_group(context, group):
    """Execute actual scope push/pop and include arguments, leaving processes unvisited."""
    included = []
    for action in group.execute(context):
        if isinstance(action, IncludeLaunchDescription):
            children = action.visit(context)  # Also evaluates its real tracking condition.
            if children is None:
                continue
            for child in children:
                if isinstance(child, SetLaunchConfiguration):
                    child.execute(context)
            included.append(dict(context.launch_configurations))
        else:
            assert isinstance(action, (PushEnvironment, PopEnvironment,
                                       PushLaunchConfigurations, PopLaunchConfigurations))
            action.execute(context)  # GroupAction's scope/environment push and pop.
    return included


def test_world_rviz_false_does_not_disable_tracker_rviz(monkeypatch):
    context, groups = prepare_launch(monkeypatch)
    assert LaunchConfiguration("tracking").perform(context) == "true"
    assert LaunchConfiguration("rviz").perform(context) == "true"
    assert LaunchConfiguration("recalibrate").perform(context) == "false"

    world = resolve_group(context, groups[0])
    assert len(world) == 1
    assert world[0]["rviz"] == "false"
    assert world[0]["monitor"] == "false"
    assert world[0]["recalibrate"] == "false"
    assert LaunchConfiguration("rviz").perform(context) == "true"

    tracker = resolve_group(context, groups[1])
    assert len(tracker) == 1
    assert tracker[0]["rviz"] == "true"
    assert LaunchConfiguration("rviz").perform(context) == "true"


def test_static_mode_skips_both_hardware_includes(monkeypatch):
    context, groups = prepare_launch(monkeypatch, tracking="false")
    before = dict(context.launch_configurations)
    assert resolve_group(context, groups[0]) == []
    assert resolve_group(context, groups[1]) == []
    assert dict(context.launch_configurations) == before


def test_explicit_recalibration_flag_reaches_camera_launch(monkeypatch):
    context, groups = prepare_launch(monkeypatch, recalibrate="true")
    assert resolve_group(context, groups[0])[0]["recalibrate"] == "true"
