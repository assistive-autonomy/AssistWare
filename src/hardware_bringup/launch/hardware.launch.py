"""RealSense tracking and RViz beside the measured, nonphysical Isaac scene."""
import os
import signal
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, GroupAction, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handler import EventHandler
from launch.events import Shutdown
from launch.events.process import SignalProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node


def _validate_f2g(context):
    if LaunchConfiguration("f2g").perform(context) == "true":
        if LaunchConfiguration("tracking").perform(context) != "true":
            raise ValueError("f2g:=true requires tracking:=true for the real camera.")
        python = Path(LaunchConfiguration("sam_python").perform(context)).expanduser()
        if not python.is_file():
            raise ValueError(f"SAM Python was not found: {python}")
    return []


def _forward_signal(context, process):
    # Isaac's python.sh owns a child interpreter; stop the whole process group.
    pid = (process.process_details or {}).get("pid")
    event = context.locals.event
    signum = signal.SIGINT if isinstance(event, Shutdown) else event.signal
    if isinstance(signum, str):
        signum = getattr(signal, signum)
    try:
        if pid and os.getpgid(pid) == pid:
            os.killpg(pid, signum)
    except ProcessLookupError:
        pass
    return []


def generate_launch_description():
    env = dict(os.environ)
    for key in ("PYTHONPATH", "OLD_PYTHONPATH", "PYTHONHOME", "PYTHONEXE", "PYTHONUSERBASE",
                "LD_LIBRARY_PATH", "LD_PRELOAD", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
                "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH", "ROS_PACKAGE_PATH"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    core = PathJoinSubstitution([LaunchConfiguration("isaac_sim_path"), "exts/isaacsim.ros2.core/jazzy"])
    env.update(ROS_DISTRO="jazzy", ROS_VERSION="2", ROS_PYTHON_VERSION="3",
               RMW_IMPLEMENTATION=os.environ.get("RMW_IMPLEMENTATION") or "rmw_fastrtps_cpp",
               AMENT_PREFIX_PATH=core,
               LD_LIBRARY_PATH=PathJoinSubstitution([core, "lib"]))
    scene = Path(get_package_share_directory("fr3_isaac")) / "sim/living_lab.usd"
    script = Path(get_package_prefix("hardware_bringup")) / "lib/hardware_bringup/static_scene.py"
    process = ExecuteProcess(
        cmd=[PathJoinSubstitution([LaunchConfiguration("isaac_sim_path"), "python.sh"]),
             "--no-ros-env", str(script), "--scene", str(scene),
             "--headless", LaunchConfiguration("headless"),
             "--tracking", LaunchConfiguration("tracking"),
             "--robot-state", LaunchConfiguration("robot_state"),
             "--joint-prefix", LaunchConfiguration("robot_joint_prefix"),
             "--f2g", LaunchConfiguration("f2g")],
        prefix=["/usr/bin/setsid"], env=env, output="screen",
        sigterm_timeout="30", sigkill_timeout="10",
        on_exit=[EmitEvent(event=Shutdown(reason="Hardware scene closed"))],
    )
    world = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("realsense_world_viz")) /
                                          "launch/world_cloud.launch.py")),
        condition=IfCondition(LaunchConfiguration("tracking")),
        launch_arguments={
            "start_camera": LaunchConfiguration("start_camera"), "rviz": "false", "monitor": "false",
            "camera_x": LaunchConfiguration("camera_x"), "camera_y": LaunchConfiguration("camera_y"),
            "yaw_deg": LaunchConfiguration("camera_yaw_deg"), "table_z": "-0.00177284545304",
            "calibration": LaunchConfiguration("calibration"),
            "recalibrate": LaunchConfiguration("recalibrate"),
        }.items())
    tracker = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("realsense_object_tracker")) /
                                          "launch/tracking.launch.py")),
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration("tracking"), "' == 'true' and '",
            LaunchConfiguration("f2g"), "' == 'false'"])),
        launch_arguments={"rviz": LaunchConfiguration("rviz")}.items())
    f2g_worker = Node(
        package="hardware_bringup", executable="realsense_f2g.py", name="realsense_f2g",
        prefix=[LaunchConfiguration("sam_python")], output="screen",
        parameters=[LaunchConfiguration("f2g_params_file")],
        condition=IfCondition(LaunchConfiguration("f2g")),
    )
    f2g_rviz = Node(
        package="rviz2", executable="rviz2", name="object_tracker_rviz",
        arguments=["-d", str(Path(get_package_share_directory("realsense_object_tracker")) / "rviz/tracking.rviz")],
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration("f2g"), "' == 'true' and '",
            LaunchConfiguration("rviz"), "' == 'true'"])),
    )
    robot_states = Node(
        package="hardware_bringup", executable="robot_state_relay.py", name="robot_state_relay",
        parameters=[{"remote_host": LaunchConfiguration("robot_host"),
                     "container": LaunchConfiguration("robot_container"),
                     "remote_topic": LaunchConfiguration("robot_joint_topic")}],
        condition=IfCondition(LaunchConfiguration("robot_state")), output="screen",
    )
    return LaunchDescription([
        DeclareLaunchArgument("isaac_sim_path", default_value=EnvironmentVariable(
            "ISAAC_SIM_PATH", default_value=str(Path.home() / "isaacsim"))),
        DeclareLaunchArgument("headless", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("tracking", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("robot_state", default_value="true", choices=["true", "false"],
                              description="Mirror measured robot joints without commanding the robot"),
        DeclareLaunchArgument("robot_host", default_value="robot@192.168.106.24"),
        DeclareLaunchArgument("robot_container", default_value="cooked_deploy"),
        DeclareLaunchArgument("robot_joint_topic", default_value="/clare/joint_states"),
        DeclareLaunchArgument("robot_joint_prefix", default_value="clare_"),
        DeclareLaunchArgument("start_camera", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("calibration", default_value="board", choices=["table", "board"]),
        DeclareLaunchArgument("recalibrate", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("f2g", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("segmenter", default_value="sam", choices=["sam"]),
        DeclareLaunchArgument("sam_python", default_value=PathJoinSubstitution([
            EnvironmentVariable("SAM2_ROOT", default_value=str(Path.home() / "sam2_home")), ".venv/bin/python"])),
        DeclareLaunchArgument("f2g_params_file", default_value=str(
            Path(get_package_share_directory("hardware_bringup")) / "config/realsense_f2g.yaml")),
        # Common rigid XY refinement from the surveyed cup/infuser centres.
        DeclareLaunchArgument("camera_x", default_value="0.721899247249493"),
        DeclareLaunchArgument("camera_y", default_value="0.154011021000441"),
        DeclareLaunchArgument("camera_yaw_deg", default_value="-88.0827882610466"),
        RegisterEventHandler(EventHandler(
            matcher=lambda event: isinstance(event, Shutdown) or (
                isinstance(event, SignalProcess) and event.process_matcher(process)),
            entities=[OpaqueFunction(function=_forward_signal, args=[process])],
        )),
        OpaqueFunction(function=_validate_f2g),
        GroupAction([world]), GroupAction([tracker]), f2g_worker, f2g_rviz, robot_states, process,
    ])
