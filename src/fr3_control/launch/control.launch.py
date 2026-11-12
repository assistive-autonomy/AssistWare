"""Explicit real-robot commands; execution is disabled by default."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('execute', default_value='false', choices=['true', 'false']),
        Node(package='fr3_control', executable='control_bridge.py', output='screen',
             sigterm_timeout='40', sigkill_timeout='5',
             parameters=[{'execute': ParameterValue(LaunchConfiguration('execute'), value_type=bool)}]),
    ])
