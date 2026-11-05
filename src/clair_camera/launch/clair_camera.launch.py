"""One Clair camera filter and RViz; camera publishing and TF run in Isaac."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    rviz = Node(
        package="rviz2", executable="rviz2", name="clair_camera_view", output="screen",
        arguments=["-d", str(Path(get_package_share_directory("clair_camera")) / "rviz" / "clair_camera.rviz")],
        parameters=[{"use_sim_time": use_sim_time}],
    )
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("max_range_m", default_value="1.2"),
        DeclareLaunchArgument("point_stride", default_value="4"),
        Node(
            package="clair_camera", executable="pointcloud_range_filter",
            name="clair_pointcloud_range_filter", output="screen",
            parameters=[{
                "input_topic": "/fr3_clair/camera/depth/points_raw",
                "output_topic": "/fr3_clair/camera/depth/points",
                "max_range_m": ParameterValue(LaunchConfiguration("max_range_m"), value_type=float),
                "point_stride": ParameterValue(LaunchConfiguration("point_stride"), value_type=int),
                "use_sim_time": use_sim_time,
            }],
        ),
        RegisterEventHandler(OnProcessExit(
            target_action=rviz, on_exit=[EmitEvent(event=Shutdown(reason="Camera view closed"))],
        )),
        rviz,
    ])
