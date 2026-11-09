"""Validate models before starting either tracker; reuse the existing world TF."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from realsense_object_tracker.model_config import validate_model_path


def start_tracking(context, share):
    get = lambda key: LaunchConfiguration(key).perform(context)
    target = get('target')
    if target not in ('both', 'tea_cup', 'tea_infuser'):
        raise ValueError('target must be both, tea_cup or tea_infuser')
    targets = ('tea_cup', 'tea_infuser') if target == 'both' else (target,)
    # Validate every required model before launching any process or RViz window.
    for selected in targets:
        validate_model_path(selected, get('cup_weights'), get('infuser_weights'))
    interpreter = Path(get('python')).expanduser()
    if not interpreter.is_file():
        raise ValueError('YOLO Python interpreter does not exist: '+str(interpreter))
    trackers = []
    handlers = []
    for selected in targets:
        parameters = {key: ParameterValue(get(key), value_type=str)
                      for key in ('cup_weights', 'infuser_weights', 'infuser_class')}
        parameters['target'] = selected
        tracker = Node(
            package='realsense_object_tracker', executable='tracker',
            name=selected if target == 'both' else 'object_tracker',
            namespace='object_tracker' if target == 'both' else '',
            prefix=[str(interpreter)], output='screen',
            parameters=[get('params'), parameters])
        trackers.append(tracker)
        handlers.append(RegisterEventHandler(OnProcessExit(
            target_action=tracker,
            on_exit=[EmitEvent(event=Shutdown(
                reason=selected+' tracker exited; closing this launch and RViz.'))])))
    rviz_config = 'tracking.rviz' if target == 'both' else 'tracking_single.rviz'
    return handlers + trackers + [
        Node(package='rviz2', executable='rviz2', name='object_tracker_rviz',
             arguments=['-d', str(share/'rviz'/rviz_config)],
             condition=IfCondition(LaunchConfiguration('rviz')))]


def generate_launch_description():
    share = Path(get_package_share_directory('realsense_object_tracker'))
    args = [DeclareLaunchArgument(name, default_value=value) for name, value in {
        'python': str(Path.home()/'ros2_ws/.venv_yolo/bin/python'),
        'params': str(share/'config/tracker.yaml'),
        'target': 'both',
        'cup_weights': str(Path.home()/'ros2_ws/yolo26n-seg.pt'),
        'infuser_weights': str(Path.home()/'ros2_ws/models/tea_infuser_yoloe.pt'),
        'infuser_class': 'tea_infuser', 'rviz': 'true',
    }.items()]
    return LaunchDescription(args + [OpaqueFunction(function=start_tracking, kwargs={'share': share})])
