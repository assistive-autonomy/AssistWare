# FR3 control

Build: `colcon build --symlink-install --packages-select fr3_control`.

Enable FCI and start NUC bringup with `bash ~/AssistWare/src/hardware_bringup/scripts/start_robot.sh`. Stop the previous bringup/control bridge before choosing a mode:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch hardware_bringup hardware.launch.py control_type:=joint execute:=true
```
Omit `execute:=true` for dry-run validation. Normal hardware bringup uses `control_type:=none`. The original standalone joint launch remains available as `ros2 launch fr3_control control.launch.py`.

MATLAB: open `src/matlab/matlab_IK_solver/hardware`; use `run_fr3_fast(q7,'open')`, `run_fr3_fast(q7,'close')`, or `run_fr3_fast()` for home with the hand unchanged.

Robot processes use Fast DDS. CookED's CRISP joint-impedance controller follows the targets; completion requires stable measured error ≤0.01 rad. Corrected joint weights and joint-7 stiffness/damping (100/10) are runtime-only. The controller returns to inactive after each command. Restart the control bridge after updating.

Command: `/fr3_hardware/joint_trajectory` (`trajectory_msgs/JointTrajectory`), one destination in at least 8 seconds. Seven arm joints preserve the gripper; append both fingers at .04/.04 to open or 0/0 to close after the arm arrives.

Measured feedback: `/hardware_bringup/robot_joint_states`. Results: `/fr3_hardware/status`. Cancel: `/fr3_hardware/cancel` (`std_srvs/Trigger`). Startup sends no targets; Ctrl+C requests cancellation of the bridge's current goal. No automatic command retries.

Cartesian velocity uses the same hardware launch:
```bash
ros2 launch hardware_bringup hardware.launch.py control_type:=velocity
```
Default: dry-run pose preview. Add `execute:=true` for physical Cartesian control.
Publish `/fr3_hardware/twist` (`geometry_msgs/TwistStamped`) at 30 Hz with a fresh timestamp and `header.frame_id: base`. Linear XYZ: m/s; angular XYZ: rad/s about the fixed base axes. The NUC integrates the previous target at 100 Hz and publishes CRISP `/clare/target_pose` using `cartesian_impedance_controller`.

MATLAB `hardware/test_velocity.m` accepts `[vx vy vz wx wy wz]`, duration and frequency. Linear: m/s; angular: rad/s about base axes. For example:
```matlab
test_velocity([.001 0 0 0 0 .01], 2, 30)
```
It prints target/TCP translation and rotation, sends zero, and confirms stopping. Run it again without relaunching; readiness prepares a fresh session from measured TCP pose.

Readbacks: `/fr3_hardware/target_pose` and `/fr3_hardware/tcp_pose` (`PoseStamped`, PC receipt timestamps). Status: `/fr3_hardware/twist_status`. Ready/stop: `/fr3_hardware/twist_ready` and `/fr3_hardware/twist_stop` (`std_srvs/Trigger`).

In execution mode the target can reach **0.087 m/s total linear speed** with close tracking. The bridge reduces the whole twist as tracking error grows. Linear targets accelerate at 0.05 m/s² and brake at 0.20 m/s². Angular targets ramp at 0.25 rad/s². Status reports `target_scale` and tracking errors.

Commands expire after 0.25 s. A timeout or stop ramps the target to rest and deactivates the controller. MATLAB calls `twist_ready` to start the next session after a confirmed stop. After a fault, inspect the robot, run `ros2 service call /fr3_hardware/twist_reset std_srvs/srv/Trigger '{}'`, then rerun MATLAB. Reset acknowledges the fault without sending motion. Obstacle clearance is not checked.
