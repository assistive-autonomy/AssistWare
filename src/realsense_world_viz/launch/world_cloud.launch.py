"""Single command: RealSense D456 + world (auto/manual TF) + RViz2.

If the RealSense camera is already running:
  ros2 launch realsense_world_viz world_cloud.launch.py start_camera:=false
"""

import math

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.substitutions import PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue


def manual_publisher(context):
    if LaunchConfiguration('calibration').perform(context) == 'board':
        return []
    if LaunchConfiguration('auto_level').perform(context).lower() in ('true', '1', 'yes'):
        return []
    get = lambda name: LaunchConfiguration(name).perform(context)
    # ROS static_transform_publisher uses radians; users specify friendly degrees.
    return [Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='world_to_camera_manual',
        output='screen',
        arguments=[
            '--x', get('camera_x'),
            '--y', get('camera_y'),
            '--z', get('camera_z'),
            '--roll', str(math.radians(float(get('roll_deg')))),
            '--pitch', str(math.radians(float(get('pitch_deg')))),
            '--yaw', str(math.radians(float(get('yaw_deg')))),
            '--frame-id', 'world',
            '--child-frame-id', get('camera_frame'),
        ],
    )]


def generate_launch_description():
    driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py',
        ])),
        launch_arguments={
            'camera_name': 'camera',
            'camera_namespace': 'camera',
            'enable_color': 'true',
            'enable_depth': 'true',
            'pointcloud.enable': 'true',
            'pointcloud.ordered_pc': 'true',  # crucial: enables lower-image tabletop ROI
            'align_depth.enable': 'true',
            'publish_tf': 'true',
        }.items(),
    )
    # Keep application flags out of the vendor driver's launch-argument parser.
    driver = GroupAction([driver], forwarding=False,
                         condition=IfCondition(LaunchConfiguration('start_camera')))

    calibrator = Node(
        package='realsense_world_viz',
        executable='auto_table_tf',
        name='auto_table_tf',
        output='screen',
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('calibration'), "' == 'table' and '",
            LaunchConfiguration('auto_level'), "' == 'true'"])),
        parameters=[{
            'cloud_topic': LaunchConfiguration('cloud_topic'),
            'camera_frame': LaunchConfiguration('camera_frame'),
            'world_frame': 'world',
            'roi_top': ParameterValue(LaunchConfiguration('roi_top'), value_type=float),
            'roi_bottom': ParameterValue(LaunchConfiguration('roi_bottom'), value_type=float),
            'roi_left': ParameterValue(LaunchConfiguration('roi_left'), value_type=float),
            'roi_right': ParameterValue(LaunchConfiguration('roi_right'), value_type=float),
            'yaw_deg': ParameterValue(LaunchConfiguration('yaw_deg'), value_type=float),
            'camera_x': ParameterValue(LaunchConfiguration('camera_x'), value_type=float),
            'camera_y': ParameterValue(LaunchConfiguration('camera_y'), value_type=float),
            'table_z': ParameterValue(LaunchConfiguration('table_z'), value_type=float),
            'camera_height': ParameterValue(LaunchConfiguration('camera_height'), value_type=float),
        }],
    )

    board_calibrator = Node(
        package='realsense_world_viz', executable='board_tf', output='screen',
        condition=IfCondition(PythonExpression(["'", LaunchConfiguration('calibration'), "' == 'board'"])),
        parameters=[{'reference_file': LaunchConfiguration('board_reference'),
                     'recalibrate': ParameterValue(LaunchConfiguration('recalibrate'), value_type=bool)}],
    )

    rviz = Node(
        package='rviz2', executable='rviz2', name='realsense_world_rviz',
        output='screen',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('realsense_world_viz'), 'rviz', 'world_cloud.rviz',
        ])],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )
    monitor = Node(
        package='realsense_world_viz', executable='cloud_monitor',
        output='screen',
        parameters=[{'cloud_topic': LaunchConfiguration('cloud_topic')}],
        condition=IfCondition(LaunchConfiguration('monitor')),
    )

    return LaunchDescription([
        DeclareLaunchArgument('start_camera', default_value='true',
                              description='true: start camera in this launch; false: reuse existing ROS driver'),
        DeclareLaunchArgument('auto_level', default_value='true',
                              description='true: automatically fit tabletop; false: manual world->camera_link TF'),
        DeclareLaunchArgument('calibration', default_value='table', choices=['table', 'board']),
        DeclareLaunchArgument('recalibrate', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('board_reference', default_value=PathJoinSubstitution([
            FindPackageShare('realsense_world_viz'), 'config', 'board_reference.json'])),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('monitor', default_value='true'),
        DeclareLaunchArgument('cloud_topic', default_value='/camera/camera/depth/color/points'),
        DeclareLaunchArgument('camera_frame', default_value='camera_link'),
        # Organized point cloud ROI (fractions of image size); tabletop normally lower half.
        DeclareLaunchArgument('roi_top', default_value='0.50'),
        DeclareLaunchArgument('roi_bottom', default_value='0.96'),
        DeclareLaunchArgument('roi_left', default_value='0.08'),
        DeclareLaunchArgument('roi_right', default_value='0.92'),
        # Auto mode: surveyed XY/yaw and tabletop Z; tilt/height come from the plane.
        # Manual mode: full extrinsic RPY and camera position.
        DeclareLaunchArgument('yaw_deg', default_value='0.0'),
        DeclareLaunchArgument('roll_deg', default_value='0.0'),
        DeclareLaunchArgument('pitch_deg', default_value='45.0'),
        DeclareLaunchArgument('camera_x', default_value='0.0'),
        DeclareLaunchArgument('camera_y', default_value='0.0'),
        DeclareLaunchArgument('table_z', default_value='0.0'),
        DeclareLaunchArgument('camera_height', default_value='0.0',
                              description='Auto mode: optional height above tabletop; 0 uses the fitted height'),
        DeclareLaunchArgument('camera_z', default_value='0.75'),
        driver, calibrator, board_calibrator, OpaqueFunction(function=manual_publisher), rviz, monitor,
    ])
