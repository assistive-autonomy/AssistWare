function goal = send_q(q,pub,hand)
% Optional hand target: 'open' or 'close'; omitted leaves it unchanged.
persistent node arm_client hand_client hand_goal options
validateattributes(q,{'numeric'},{'real','finite','vector','numel',7});
if isempty(node)
    node=ros2node('/matlab_fr3_commands');
    options=ros2ActionSendGoalOptions(GoalRespFcn=@(~)[]);
end
action_name=strrep(pub.TopicName,'/joint_trajectory','/follow_joint_trajectory');
if isempty(arm_client) || ~strcmp(arm_client.ActionName,action_name)
    arm_client=ros2actionclient(node,action_name,'control_msgs/FollowJointTrajectory');
end
waitForServer(arm_client,'Timeout',10);
msg=ros2message(pub);
msg.joint_names=cellstr("fr3_joint"+string((1:7)'));
msg.points=ros2message('trajectory_msgs/JointTrajectoryPoint');
[msg.points.velocities,msg.points.accelerations,msg.points.effort]=deal([]);
msg.points.positions=double(q(:));
msg.points.time_from_start=ros2duration(2);
if nargin>2
    hand=validatestring(hand,{'open','close'});
    if isempty(hand_goal)
        hand_client=ros2actionclient(node,'/fr3/gripper_controller/follow_joint_trajectory','control_msgs/FollowJointTrajectory');
        hand_goal=ros2message(hand_client);
        hand_goal.trajectory=msg;
        hand_goal.trajectory.joint_names={'fr3_finger_joint1';'fr3_finger_joint2'};
        hand_goal.trajectory.points.time_from_start=ros2duration(5);
    end
    waitForServer(hand_client,'Timeout',10);
    hand_goal.trajectory.points.positions=repmat(.04*strcmp(hand,'open'),2,1);
    hand_command=sendGoal(hand_client,hand_goal,options);
    if isempty(hand_command.GoalUUID), error('FR3 finger trajectory was rejected.'); end
end
command=ros2message(arm_client); command.trajectory=msg;
goal=sendGoal(arm_client,command,options);
if isempty(goal.GoalUUID), error('FR3 arm trajectory was rejected.'); end
end
