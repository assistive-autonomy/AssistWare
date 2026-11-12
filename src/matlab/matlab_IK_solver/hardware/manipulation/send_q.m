function goal = send_q(q,params,hand,duration)
% send_q(q7,params) preserves the hand; add 'open' or 'close' to command it.
if nargin<3, hand=[]; end
if nargin<4, duration=8; end
validateattributes(q,{'numeric'},{'real','finite','vector','numel',7});
validateattributes(duration,{'numeric'},{'real','finite','scalar','>=',8});
msg = ros2message(params.send_pose_pub);
msg.header.stamp = ros2time(params.node,'now','system');
msg.joint_names = params.joint_names;
msg.points = ros2message('trajectory_msgs/JointTrajectoryPoint');
msg.points.positions = double(q(:));
if ~isempty(hand)
    hand = validatestring(hand,{'open','close'});
    msg.joint_names = [params.joint_names;params.finger_names];
    msg.points.positions = [msg.points.positions;repmat(.04*strcmp(hand,'open'),2,1)];
end
msg.points.velocities = zeros(numel(msg.joint_names),1);
msg.points.accelerations = zeros(numel(msg.joint_names),1);
msg.points.effort = [];
msg.points.time_from_start = ros2duration(duration);
goal = struct('id',sprintf('%d:%u',msg.header.stamp.sec,msg.header.stamp.nanosec), ...
    'target',reshape(msg.points.positions,1,[]),'duration',double(duration));
send(params.send_pose_pub,msg);
end
