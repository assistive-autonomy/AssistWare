"""RealSense tracking and RViz beside the measured, nonphysical Isaac scene."""
import json
import os
import signal
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, GroupAction, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler, SetLaunchConfiguration
from launch.conditions import IfCondition
from launch.event_handler import EventHandler
from launch.event_handlers import OnShutdown
from launch.events import Shutdown
from launch.events.process import SignalProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from realsense_Extrinsics_calibraion.launch_support import camera_driver
from realsense_object_tracker.object_config import colors_for, load_objects


def _validate_tracking(context):
    get = lambda name: LaunchConfiguration(name).perform(context)
    direct, f2g = get('direct_ptc_tracker') == 'true', get('f2g') == 'true'
    if get('execute') == 'true' and get('control_type') == 'none':
        raise ValueError('execute:=true requires control_type:=joint or control_type:=velocity.')
    if direct and f2g:
        raise ValueError('Choose direct_ptc_tracker:=true or f2g:=true; both publish the same object topics.')
    if (direct or f2g) and get('tracking') != 'true':
        raise ValueError('Object tracking requires tracking:=true for the real camera.')
    objects = load_objects(get('objects_file'))
    actions = [SetLaunchConfiguration('object_names_json', json.dumps(objects)),
               SetLaunchConfiguration('object_colors_json', json.dumps(colors_for(objects)))]
    if f2g:
        python = Path(get(get('segmenter') + '_python')).expanduser()
        if not python.is_file():
            raise ValueError(f'{get("segmenter").upper()} Python was not found: {python}')
        actions.append(SetLaunchConfiguration('segmenter_python', str(python)))
    return actions


def _f2g_rviz(context):
    from realsense_object_tracker.tracking_rviz import build_tracking_rviz, remove_tracking_rviz

    path = build_tracking_rviz(load_objects(LaunchConfiguration('objects_file').perform(context)))
    return [RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(
                function=remove_tracking_rviz, args=[path])])),
            Node(package='rviz2', executable='rviz2', name='object_tracker_rviz',
                 arguments=['-d', str(path)], output='screen')]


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
             "--f2g", LaunchConfiguration("f2g"),
             "--objects", LaunchConfiguration("object_names_json"),
             "--object-colors", LaunchConfiguration("object_colors_json")],
        prefix=["/usr/bin/setsid"], env=env, output="screen",
        sigterm_timeout="30", sigkill_timeout="10",
        on_exit=[EmitEvent(event=Shutdown(reason="Hardware scene closed"))],
    )
    camera = GroupAction([camera_driver()], condition=IfCondition(LaunchConfiguration("tracking")))
    saved_extrinsics = Node(
        package="realsense_Extrinsics_calibraion", executable="saved_extrinsics", output="screen",
        condition=IfCondition(LaunchConfiguration("tracking")),
        on_exit=[EmitEvent(event=Shutdown(reason="Saved camera extrinsics publisher stopped"))],
    )
    tracker = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("realsense_object_tracker")) /
                                          "launch/tracking.launch.py")),
        condition=IfCondition(LaunchConfiguration("direct_ptc_tracker")),
        launch_arguments={"rviz": LaunchConfiguration("rviz"),
                          "objects_file": LaunchConfiguration("objects_file")}.items())
    f2g_worker = Node(
        package="hardware_bringup", executable="realsense_f2g.py", name="realsense_f2g",
        prefix=[LaunchConfiguration("segmenter_python")], output="screen",
        parameters=[LaunchConfiguration("f2g_params_file"), {
            "segmenter": LaunchConfiguration("segmenter"),
            "objects_file": LaunchConfiguration("objects_file")}],
        condition=IfCondition(LaunchConfiguration("f2g")),
    )
    f2g_rviz = OpaqueFunction(function=_f2g_rviz,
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
    control_parameters = [{
        "execute": ParameterValue(LaunchConfiguration("execute"), value_type=bool),
        "remote_host": LaunchConfiguration("robot_host"),
        "container": LaunchConfiguration("robot_container"),
    }]
    joint_control = Node(
        package="fr3_control", executable="control_bridge.py", output="screen",
        parameters=control_parameters, sigterm_timeout="40", sigkill_timeout="5",
        condition=IfCondition(PythonExpression(["'", LaunchConfiguration("control_type"), "' == 'joint'"])),
    )
    velocity_control = Node(
        package="fr3_control", executable="twist_bridge.py", output="screen",
        parameters=control_parameters, sigterm_timeout="20", sigkill_timeout="3",
        condition=IfCondition(PythonExpression(["'", LaunchConfiguration("control_type"), "' == 'velocity'"])),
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
        DeclareLaunchArgument("control_type", default_value="none", choices=["none", "joint", "velocity"],
                              description="Robot command bridge; none keeps normal bringup read-only"),
        DeclareLaunchArgument("execute", default_value="false", choices=["true", "false"],
                              description="Enable physical commands for the selected control bridge"),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("objects_file", default_value=str(
            Path(get_package_share_directory("realsense_object_tracker")) / "config/objects.yaml"),
                              description="Ordered object names shared by direct tracking, SAM, YOLO and Isaac"),
        DeclareLaunchArgument("direct_ptc_tracker", default_value="false", choices=["true", "false"],
                              description="Manual box tracking with direct RGB-D position estimation"),
        DeclareLaunchArgument("f2g", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("segmenter", default_value="sam", choices=["sam", "yolo"]),
        DeclareLaunchArgument("sam_python", default_value=PathJoinSubstitution([
            EnvironmentVariable("SAM2_ROOT", default_value=str(Path.home() / "sam2_home")), ".venv/bin/python"])),
        DeclareLaunchArgument("yolo_python", default_value=PathJoinSubstitution([
            EnvironmentVariable("YOLO_ROOT", default_value=str(Path.home() / "yolo_home")), ".venv/bin/python"])),
        DeclareLaunchArgument("f2g_params_file", default_value=str(
            Path(get_package_share_directory("hardware_bringup")) / "config/realsense_f2g.yaml")),
        RegisterEventHandler(EventHandler(
            matcher=lambda event: isinstance(event, Shutdown) or (
                isinstance(event, SignalProcess) and event.process_matcher(process)),
            entities=[OpaqueFunction(function=_forward_signal, args=[process])],
        )),
        OpaqueFunction(function=_validate_tracking),
        camera, saved_extrinsics, GroupAction([tracker]), f2g_worker, f2g_rviz, robot_states,
        joint_control, velocity_control, process,
    ])
