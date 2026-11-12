# FR3 control

Build: `colcon build --symlink-install --packages-select fr3_control`.

Keep `hardware_bringup` running for feedback, or run `ros2 run hardware_bringup robot_state_relay.py` alone. Start the bridge in another terminal before MATLAB:
```bash
source ~/AssistWare/install/setup.bash
```

Validate commands without moving hardware:
```bash
ros2 launch fr3_control control.launch.py
```

Physical execution (FCI active; start NUC bringup with `bash ~/AssistWare/src/hardware_bringup/scripts/start_robot.sh`):
```bash
ros2 launch fr3_control control.launch.py execute:=true
```

MATLAB: open `src/matlab/matlab_IK_solver/hardware`; use `run_fr3_fast(q7,'open')`, `run_fr3_fast(q7,'close')`, or `run_fr3_fast()` for home with the hand unchanged.

Robot processes use Fast DDS. CookED's CRISP joint-impedance controller follows the targets; completion requires stable measured error ≤0.01 rad. Corrected joint weights and joint-7 stiffness/damping (100/10) are runtime-only. The controller returns to inactive after each command. Restart the control bridge after updating.

Command: `/fr3_hardware/joint_trajectory` (`trajectory_msgs/JointTrajectory`), one destination in at least 8 seconds. Seven arm joints preserve the gripper; append both fingers at .04/.04 to open or 0/0 to close after the arm arrives.

Measured feedback: `/hardware_bringup/robot_joint_states`. Results: `/fr3_hardware/status`. Cancel: `/fr3_hardware/cancel` (`std_srvs/Trigger`). Startup sends no targets; Ctrl+C requests cancellation of the bridge's current goal. No automatic command retries.
