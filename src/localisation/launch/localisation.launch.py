from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def generate_launch_description():
    config = Path(get_package_share_directory('fr3_isaac')) / 'config/bringup.yaml'
    names = [Path(path).name for path in yaml.safe_load(config.read_text())['scene_objects']['paths']]
    return LaunchDescription([
        DeclareLaunchArgument('type', default_value='sim', choices=['sim', 'real']),
        DeclareLaunchArgument('echo', default_value='false', choices=['true', 'false']),
        Node(package='localisation', executable='localisation_node.py', name='localisation',
             output='screen', parameters=[{
                 'type': ParameterValue(LaunchConfiguration('type'), value_type=str),
                 'object_names': names,
                 'echo': ParameterValue(LaunchConfiguration('echo'), value_type=bool)}]),
    ])
