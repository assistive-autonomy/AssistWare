from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = Path(get_package_share_directory("sam2_segmentation")) / "config" / "sam2.yaml"
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=str(config)),
        DeclareLaunchArgument("display", default_value="true"),
        Node(
            package="sam2_segmentation", executable="sam2_masks", name="sam2_masks",
            output="screen", parameters=[LaunchConfiguration("params_file"), {
                "display": ParameterValue(LaunchConfiguration("display"), value_type=bool),
            }],
        ),
    ])
