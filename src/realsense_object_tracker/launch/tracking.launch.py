"""Manually select configured objects; reuse the running camera and saved world TF."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler, SetLaunchConfiguration
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from realsense_object_tracker.object_config import load_objects
from realsense_object_tracker.tracking_rviz import build_tracking_rviz, remove_tracking_rviz


def _prepare_rviz(context, template):
    objects = load_objects(LaunchConfiguration('objects_file').perform(context))
    path = build_tracking_rviz(objects, template)
    return [SetLaunchConfiguration('tracking_rviz_file', path), RegisterEventHandler(OnShutdown(
        on_shutdown=[OpaqueFunction(function=remove_tracking_rviz, args=[path])]))]


def generate_launch_description():
    share = Path(get_package_share_directory('realsense_object_tracker'))
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('objects_file', default_value=str(share / 'config/objects.yaml')),
        OpaqueFunction(function=_prepare_rviz, args=[share / 'rviz/tracking.rviz']),
        Node(package='realsense_object_tracker', executable='tracker', name='object_tracker',
             parameters=[str(share / 'config/tracker.yaml'),
                         {'objects_file': LaunchConfiguration('objects_file')}], output='screen',
             on_exit=[EmitEvent(event=Shutdown(reason='Object tracker stopped'))]),
        Node(package='rviz2', executable='rviz2', name='object_tracker_rviz',
             arguments=['-d', LaunchConfiguration('tracking_rviz_file')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
