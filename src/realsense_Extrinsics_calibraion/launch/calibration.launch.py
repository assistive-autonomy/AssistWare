"""Start the camera, save fresh extrinsics from the fixed board, and inspect RViz."""
from launch import LaunchDescription
from launch.actions import EmitEvent, OpaqueFunction
from launch.events import Shutdown
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path

from realsense_Extrinsics_calibraion.launch_support import camera_driver


def generate_launch_description():
    share = Path(get_package_share_directory('realsense_Extrinsics_calibraion'))
    return LaunchDescription([
        OpaqueFunction(function=lambda context: [camera_driver()]),
        Node(package='realsense_Extrinsics_calibraion', executable='board_tf', output='screen',
             on_exit=[EmitEvent(event=Shutdown(reason='Camera calibration publisher stopped'))]),
        Node(package='rviz2', executable='rviz2', name='camera_calibration_rviz',
             arguments=['-d', str(share / 'rviz/world_cloud.rviz')], output='screen'),
    ])
