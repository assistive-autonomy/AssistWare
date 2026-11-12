function params = subscribe_fr3_fast()
% Hardware feedback and command endpoints; no simulation model is needed.
params.node = ros2node('/matlab_fr3_hardware');
params.joint_names = cellstr("clare_fr3_joint"+string((1:7)'));
params.finger_names = cellstr("clare_fr3_finger_joint"+string((1:2)'));
params.joints = ros2subscriber(params.node,'/hardware_bringup/robot_joint_states', ...
    'sensor_msgs/JointState',Reliability="besteffort",Depth=1,EnableCallback=false);
params.status = ros2subscriber(params.node,'/fr3_hardware/status', ...
    'std_msgs/String',Reliability="reliable",Depth=10,EnableCallback=false);
params.send_pose_pub = ros2publisher(params.node,'/fr3_hardware/joint_trajectory', ...
    'trajectory_msgs/JointTrajectory',Reliability="reliable",Depth=1);
params.ready = ros2svcclient(params.node,'/fr3_hardware/ready','std_srvs/Trigger');
params.cancel = ros2svcclient(params.node,'/fr3_hardware/cancel','std_srvs/Trigger');
try
    waitForServer(params.ready,'Timeout',10);
    waitForServer(params.cancel,'Timeout',10);
catch cause
    problem = MException('fr3:hardware:BridgeUnavailable', ...
        ['Control bridge unavailable. In a separate terminal run:\n' ...
         'source ~/AssistWare/install/setup.bash\n' ...
         'ros2 launch fr3_control control.launch.py execute:=true\n' ...
         'Omit execute:=true for validation without motion. Keep the terminal open.\n' ...
         'If already running, use the same ROS_DOMAIN_ID as MATLAB.']);
    throwAsCaller(addCause(problem,cause));
end
response = call(params.ready,'Timeout',10);
if ~response.success, error('fr3:hardware:NotReady','%s',response.message); end
fprintf('Hardware bridge: %s\n',response.message);
pause(.2); % Allow command/status discovery before the single publication.
params.q = wait_q(params);
end
