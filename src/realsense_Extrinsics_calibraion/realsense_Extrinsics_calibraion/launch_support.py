"""Identical camera settings for calibration and hardware tracking."""
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def camera_driver():
    driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py',
        ])),
        launch_arguments={
            'camera_name': 'camera', 'camera_namespace': 'camera',
            'enable_color': 'true', 'enable_depth': 'true',
            'pointcloud.enable': 'true', 'pointcloud.ordered_pc': 'true',
            'align_depth.enable': 'true', 'publish_tf': 'true',
        }.items(),
    )
    return GroupAction([driver], forwarding=False)
