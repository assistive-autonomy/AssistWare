# FR3 ROS 2 bringup for Isaac Sim

`fr3_isaac` is a standard `ament_cmake` ROS 2 package for the existing living-lab
scene. It has exactly two Python source files:

- `src/fr3_isaac/launch/fr3.launch.py`: launches Isaac using its own Python runtime.
- `src/fr3_isaac/scripts/fr3_node.py`: opens the scene and owns controller startup,
  Cartesian impedance, physical grasping, scene-object publishing and the command client.

The controller manager and Cartesian torque servo stay inside Isaac. Original
`/fr3` topic, action, service and parameter names are retained. The saved USD no
longer starts separate Python behaviors.

## Build once

Requires Ubuntu 24.04, ROS 2 Jazzy, colcon, and NVIDIA Isaac Sim 6.1 with its
bundled `isaacsim.ros2.control` extension. Isaac defaults to `~/isaacsim`.

```bash
cd ~/fr3_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select fr3_isaac
source install/setup.bash
```

Source ROS and `~/fr3_ws/install/setup.bash` in each new terminal. Rebuild after
changing the executable: CMake installs it as `fr3_node`. Launch, configuration
and assets use the symlink installation.

## Start everything with one command

```bash
ros2 launch fr3_isaac fr3.launch.py
```

Isaac opens the packaged living-lab scene, starts playback, and brings up the
robot, clock, controllers and object publishers. Wait for `FR3 READY` and
`SCENE OBJECTS READY` before sending commands. Ctrl-C closes the simulation.
Pause/Play resumes; Stop/Play rebuilds the controller's simulation views.

```bash
# Optional launch arguments:
ros2 launch fr3_isaac fr3.launch.py headless:=true
ros2 launch fr3_isaac fr3.launch.py isaac_sim_path:=/path/to/isaacsim
ros2 launch fr3_isaac fr3.launch.py config:=/absolute/path/to/bringup.yaml
ros2 launch fr3_isaac fr3.launch.py scene:=/absolute/path/to/scene.usd
ros2 launch fr3_isaac fr3.launch.py ros_domain_id:=10
```

`ISAAC_SIM_PATH` overrides the default installation directory. The launch uses
`ROS_DOMAIN_ID` from the shell, defaulting to `0`. Command terminals must use the
same domain, e.g. `export ROS_DOMAIN_ID=10` for the final example. Launch isolates
Isaac's bundled ROS libraries from the system ROS process; clients continue
running in the sourced Jazzy shell.

## Configuration

- `src/fr3_isaac/config/bringup.yaml`: scene/controller-YAML paths, robot prim,
  physics, startup controllers/timeouts, PhysX drive/solver settings, Cartesian
  impedance defaults, grasp forces, and object-publisher paths/rate.
- `src/fr3_isaac/config/controllers.yaml`: standard ROS controller parameters,
  PID gains, command/state interfaces and trajectory constraints.

Paths in the YAML are relative to that YAML file. When copying it elsewhere,
update `scene` and `controller_config`. The `scene` launch argument is relative
to the terminal's working directory. Custom scenes must contain the configured
FR3 and object prims, with the old FR3 autostart/publisher script bindings
removed. Interface names remain `/fr3`.

Defaults preserve CPU physics at 1 ms and controller-manager updates at 1000 Hz;
the two rates must agree. Startup activates `joint_state_broadcaster`,
`arm_controller` and `gripper_controller`, while loading/configuring
`arm_position_controller` and `arm_cartesian_controller` as inactive.

Original effort PID gains, anti-windup, trajectory tolerances/cancellation,
PhysX drives, gravity, self-collision, Cartesian torque limits and grasp contact
checks are preserved. Effort clamps come from each USD joint's actual maximum
force. Cartesian torque stays in the physics PRE-step. The URDF export fix
retains the arm, fixed hand links and both fingers in the published model.

The four local object models, textures and custom collision assets are packaged
under `sim/assets/`, removing the external dependency on `~/assests`. NVIDIA FR3
and RealSense payloads retain their original NVIDIA URLs and require network
access or an existing asset cache. The stale reference to the absent
`clair_camera_ros.usda` layer was removed.

The kitchen island has a fitted static box collider and the floor has a static
mesh collider. The cup and blue plate retain their hollow collision shells.
The cup's collision shell follows its visual mesh, including local mesh transforms.
Continuous collision detection is enabled for the movable props to reduce
tunneling through thin surfaces.

## Arm and gripper commands

The former `python3 fr3.py ...` client is a subcommand of the same executable:

```bash
# Seven joint angles in radians; effort mode is the default.
ros2 run fr3_isaac fr3_node move 0 -0.7854 0 -2.3562 0 1.5708 0.7854

# Position mode, opening the gripper at the same time.
ros2 run fr3_isaac fr3_node move 0 -0.7854 0 -2.3562 0 1.5708 0.7854 \
  --controller position --gripper open

ros2 run fr3_isaac fr3_node gripper state
ros2 run fr3_isaac fr3_node gripper open
ros2 run fr3_isaac fr3_node gripper close
ros2 run fr3_isaac fr3_node gripper 0.04
```

CLI gripper width is the total opening in metres (`0` to `0.08`). Direct
trajectories specify each finger position: `[0.02, 0.02]` means 4 cm total.
The client retains settling/limit checks and Ctrl-C cancellation with
deceleration and hold. `--seconds` sets minimum trajectory duration;
`--controller torque` remains an alias for `effort`.

Publishing to an inactive controller does not select it. The existing
controller-selection services manage the complete handoff:

```bash
ros2 service call /fr3/select_controller/position std_srvs/srv/Trigger '{}'
ros2 service call /fr3/select_controller/effort std_srvs/srv/Trigger '{}'
ros2 service call /fr3/select_controller/cartesian std_srvs/srv/Trigger '{}'
```

Cartesian mode accepts `geometry_msgs/msg/PoseStamped` on
`/fr3/cartesian_impedance/target_pose`, in `world` or `fr3_link0`, controlling
`fr3_hand_tcp`. Original 15 cm / 60 degree target bounds and reference filtering
remain. `/fr3/cartesian_impedance/enable` uses `std_srvs/srv/SetBool`. Parameters
remain on `/fr3/cartesian_impedance`:

```bash
ros2 param set /fr3/cartesian_impedance stiffness '[600.0, 600.0, 600.0, 60.0, 60.0, 60.0]'
ros2 param set /fr3/cartesian_impedance damping_ratio 1.0
ros2 param set /fr3/cartesian_impedance nullspace_stiffness 5.0
```

Physical grasp services `/fr3/grasp/tea_cup`, `/fr3/grasp/tea_infuser` and
`/fr3/release` use `std_srvs/srv/Trigger`. They retain bilateral contact checks,
20 N / 5 N per-finger limits and payload gravity support. Objects remain dynamic.

## ROS interfaces

The expected `ros2 topic list` remains:

```text
/clock
/diagnostics
/fr3/arm_cartesian_controller/controller_state
/fr3/arm_cartesian_controller/joint_trajectory
/fr3/arm_cartesian_controller/transition_event
/fr3/arm_controller/controller_state
/fr3/arm_controller/joint_trajectory
/fr3/arm_controller/transition_event
/fr3/arm_position_controller/controller_state
/fr3/arm_position_controller/joint_trajectory
/fr3/arm_position_controller/speed_scaling_input
/fr3/arm_position_controller/transition_event
/fr3/cartesian_impedance/current_pose
/fr3/cartesian_impedance/target_pose
/fr3/controller_manager/activity
/fr3/controller_manager/introspection_data/full
/fr3/controller_manager/introspection_data/names
/fr3/controller_manager/introspection_data/values
/fr3/controller_manager/statistics/full
/fr3/controller_manager/statistics/names
/fr3/controller_manager/statistics/values
/fr3/dynamic_joint_states
/fr3/gripper_controller/controller_state
/fr3/gripper_controller/joint_trajectory
/fr3/gripper_controller/speed_scaling_input
/fr3/gripper_controller/transition_event
/fr3/joint_state_broadcaster/transition_event
/fr3/joint_states
/fr3/object_box_poses
/fr3/object_dimensions
/fr3/object_grasp_poses
/fr3/object_meshes
/fr3/object_names
/fr3/object_poses
/fr3/robot_description
/parameter_events
/rosout
```

All four trajectory controllers expose their `follow_joint_trajectory` actions.
Joint feedback includes seven arm joints and two fingers; match by joint name.
Controller diagnostics, introspection and statistics use the existing backend.

The six object topics publish at 20 Hz in simulation time, in the world frame,
using metres and xyzw quaternions. Default ordering follows `scene_objects.paths`:
`plate`, `tea_infuser`, `blue_ceramic_plate`, `tea_cup`.
`object_names` is a JSON string; pose arrays, dimensions and mesh markers share
that order. Grasp geometry, clearance checks, hollow collision assets and mesh
proxies retain the previous implementation.

```bash
ros2 topic list
ros2 control list_controllers -c /fr3/controller_manager
ros2 control list_hardware_interfaces -c /fr3/controller_manager
ros2 topic echo /fr3/joint_states --once
ros2 topic echo /fr3/object_names --once
```

See [ROS 2 package installation conventions](https://docs.ros.org/en/jazzy/How-To-Guides/Ament-CMake-Documentation.html)
and [Isaac's standalone launch workflow](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/ros2_tutorials/tutorial_ros2_launch.html).
