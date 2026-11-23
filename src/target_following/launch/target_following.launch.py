"""Launch the existing Isaac scene with a draggable Cartesian target."""
from pathlib import Path
import math
import runpy

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handler import EventHandler
from launch.events import Shutdown
from launch.events.process import SignalProcess
from launch.substitutions import EnvironmentVariable, LaunchConfiguration


def _bringup(context):
    fr3_share = Path(get_package_share_directory("fr3_isaac"))
    # Reuse the tested Isaac ROS environment and process-group shutdown handling.
    base = runpy.run_path(str(fr3_share / "launch" / "fr3.launch.py"))
    root = Path(LaunchConfiguration("isaac_sim_path").perform(context)).expanduser().resolve()
    if not (root / "python.sh").is_file():
        raise RuntimeError(f"Isaac Sim python.sh was not found: {root}")
    runner = Path(get_package_prefix("target_following")) / "lib/target_following/target_following"
    fr3 = Path(get_package_prefix("fr3_isaac")) / "lib/fr3_isaac/fr3_node"
    cmd = [str(root / "python.sh"), str(runner), str(fr3), "bringup",
           "--config", str(fr3_share / "config/bringup.yaml"),
           "--object-pose-topic", "/fr3/object_poses"]
    if LaunchConfiguration("headless").perform(context).lower() == "true":
        cmd.append("--headless")
    max_speed = float(LaunchConfiguration("max_speed").perform(context))
    max_acceleration = float(LaunchConfiguration("max_acceleration").perform(context))
    if not math.isfinite(max_speed) or max_speed <= 0:
        raise ValueError("max_speed must be finite and positive (metres per simulation second)")
    if not math.isfinite(max_acceleration) or max_acceleration <= 0:
        raise ValueError("max_acceleration must be finite and positive (metres per simulation second squared)")
    env = base["_isaac_environment"](context, root)
    env["TARGET_FOLLOWING_MAX_SPEED"] = str(max_speed)
    env["TARGET_FOLLOWING_MAX_ACCELERATION"] = str(max_acceleration)
    process = ExecuteProcess(
        cmd=cmd, prefix=["/usr/bin/setsid"], name="target_following_isaac",
        env=env, output="screen",
        sigterm_timeout="30", sigkill_timeout="10",
        on_exit=[EmitEvent(event=Shutdown(reason="Target-following Isaac Sim exited"))])
    handler = RegisterEventHandler(EventHandler(
        matcher=lambda event: isinstance(event, Shutdown) or (
            isinstance(event, SignalProcess) and event.process_matcher(process)),
        entities=[OpaqueFunction(function=base["_forward_signal"], args=[process])]))
    return [handler, process]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("isaac_sim_path", default_value=EnvironmentVariable(
            "ISAAC_SIM_PATH", default_value=str(Path.home() / "isaacsim"))),
        DeclareLaunchArgument("headless", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("max_speed", default_value="0.35",
                             description="Maximum reference speed in metres per simulation second"),
        DeclareLaunchArgument("max_acceleration", default_value="0.8",
                             description="Maximum reference acceleration/braking in metres per simulation second squared"),
        DeclareLaunchArgument("ros_domain_id", default_value=EnvironmentVariable("ROS_DOMAIN_ID", default_value="0")),
        OpaqueFunction(function=_bringup),
    ])
