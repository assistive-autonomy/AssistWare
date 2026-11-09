from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('echo', default_value='false', choices=['true', 'false']),
        Node(package='localisation', executable='localisation_node.py', name='localisation',
             output='screen', parameters=[{
                 'echo': ParameterValue(LaunchConfiguration('echo'), value_type=bool)}]),
    ])
