"""Bring up the FR3 scene and its existing controllers in one Isaac process."""

import os
import signal
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handler import EventHandler
from launch.events import Shutdown
from launch.events.process import SignalProcess
from launch.substitutions import EnvironmentVariable, LaunchConfiguration


def _isaac_environment(context, isaac_root):
    # ros2 launch uses system ROS Python. Isaac must load its own ROS build and
    # bundled Python dependencies, even when this shell has sourced ROS first.
    env = dict(context.environment)
    for key in (
        "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH",
        "ROS_PACKAGE_PATH", "PYTHONPATH", "OLD_PYTHONPATH", "PYTHONHOME",
        "PYTHONEXE", "PYTHONUSERBASE", "VIRTUAL_ENV", "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV", "LD_PRELOAD", "QT_PLUGIN_PATH", "QML2_IMPORT_PATH",
    ):
        env.pop(key, None)
    core = isaac_root / "exts" / "isaacsim.ros2.core" / "jazzy"
    control = isaac_root / "exts" / "isaacsim.ros2.control" / "jazzy"
    for prefix in (core, control):
        if not (prefix / "lib").is_dir():
            raise RuntimeError(f"Isaac Sim's bundled ROS 2 Jazzy runtime is missing: {prefix}")
    rmw = env.get("RMW_IMPLEMENTATION") or "rmw_fastrtps_cpp"
    if not (core / "lib" / f"lib{rmw}.so").is_file():
        raise RuntimeError(f"Isaac Sim does not bundle the requested RMW implementation: {rmw}")
    env.update({
        "ISAAC_SIM_PATH": str(isaac_root),
        "ROS_DISTRO": "jazzy",
        "ROS_VERSION": "2",
        "ROS_PYTHON_VERSION": "3",
        "ROS_DOMAIN_ID": LaunchConfiguration("ros_domain_id").perform(context),
        "RMW_IMPLEMENTATION": rmw,
        "LD_LIBRARY_PATH": os.pathsep.join((str(control / "lib"), str(core / "lib"))),
        "AMENT_PREFIX_PATH": os.pathsep.join((str(control), str(core))),
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    # Keep display, GPU, and DDS transport settings from the user's shell.
    env["PATH"] = os.pathsep.join(
        path for path in env.get("PATH", os.defpath).split(os.pathsep)
        if path and not path.startswith("/opt/ros/")
    )
    return env


def _bringup(context):
    isaac_root = Path(LaunchConfiguration("isaac_sim_path").perform(context)).expanduser().resolve()
    python_sh = isaac_root / "python.sh"
    if not python_sh.is_file():
        raise RuntimeError(f"Isaac Sim python.sh was not found: {python_sh}")
    config = Path(LaunchConfiguration("config").perform(context)).expanduser().resolve()
    if not config.is_file():
        raise RuntimeError(f"FR3 bringup configuration was not found: {config}")
    executable = Path(get_package_prefix("fr3_isaac")) / "lib" / "fr3_isaac" / "fr3_node"
    cmd = [str(python_sh)]
    if LaunchConfiguration("f2g").perform(context).lower() == "true":
        cmd.append(str(Path(get_package_share_directory("f2g")) / "run_fr3_f2g.py"))
    cmd.extend([str(executable), "bringup", "--config", str(config)])
    scene = LaunchConfiguration("scene").perform(context)
    if scene:
        cmd.extend(["--scene", str(Path(scene).expanduser().resolve())])
    if LaunchConfiguration("headless").perform(context).lower() == "true":
        cmd.append("--headless")
    process = ExecuteProcess(
        cmd=cmd,
        prefix=["/usr/bin/setsid"],
        name="fr3_isaac",
        env=_isaac_environment(context, isaac_root),
        output="screen",
        sigterm_timeout="30",
        sigkill_timeout="10",
        on_exit=[EmitEvent(event=Shutdown(reason="FR3 Isaac Sim exited"))],
    )
    # python.sh starts a child interpreter. Signal the dedicated process group
    # so Ctrl-C and launch's timeout escalation reach that interpreter too.
    handler = RegisterEventHandler(EventHandler(
        matcher=lambda event: isinstance(event, Shutdown) or (
            isinstance(event, SignalProcess) and event.process_matcher(process)
        ),
        entities=[OpaqueFunction(function=_forward_signal, args=[process])],
    ))
    return [handler, process]


def _forward_signal(context, process):
    details = process.process_details or {}
    pid = details.get("pid")
    event = context.locals.event
    signum = signal.SIGINT if isinstance(event, Shutdown) else event.signal
    if isinstance(signum, str):
        signum = getattr(signal, signum)
    if pid:
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, signum)
        except ProcessLookupError:
            pass
    return []


def generate_launch_description():
    share = Path(get_package_share_directory("fr3_isaac"))
    return LaunchDescription([
        DeclareLaunchArgument(
            "isaac_sim_path",
            default_value=EnvironmentVariable("ISAAC_SIM_PATH", default_value=str(Path.home() / "isaacsim")),
            description="Isaac Sim installation directory containing python.sh.",
        ),
        DeclareLaunchArgument(
            "config", default_value=str(share / "config" / "bringup.yaml"),
            description="FR3 bringup YAML configuration.",
        ),
        DeclareLaunchArgument(
            "scene", default_value="",
            description="Optional USD scene override; otherwise use the YAML scene.",
        ),
        DeclareLaunchArgument(
            "headless", default_value="false", choices=["true", "false"],
            description="Run Isaac Sim without its graphical window.",
        ),
        DeclareLaunchArgument(
            "f2g", default_value="false", choices=["true", "false"],
            description="Start the F2G camera client; its pose server must already be running.",
        ),
        DeclareLaunchArgument(
            "ros_domain_id", default_value=EnvironmentVariable("ROS_DOMAIN_ID", default_value="0"),
            description="ROS 2 DDS domain shared with the client shell.",
        ),
        OpaqueFunction(function=_bringup),
    ])
