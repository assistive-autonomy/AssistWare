function goal = sourcing(params, hand_state)
% Omit hand_state to preserve the active grasp while returning home.
persistent node controller
if isempty(node) || node~=params.node
    controller = ros2svcclient(params.node,'/fr3/select_controller/position','std_srvs/Trigger');
    waitForServer(controller,'Timeout',10);
    node = params.node;
end
response = call(controller,'Timeout',10);
if ~response.success, error('%s',response.message); end
source = [0 -.7854 0 -2.3562 0 1.5708 .7854];
if nargin>1
    goal = send_q(source, params.send_pose_pub, hand_state);
else
    goal = send_q(source, params.send_pose_pub);
end
end
