function [success,info] = func1(target_object)
params = subscribe_fr3_fast(target_object, "open");
fprintf('Home and approach...\n');
pre_grasp(params, "open")
fprintf('Grasping %s...\n',target_object);
[success,info] = grasp(params,target_object);
if ~success, error('Grasp failed: %s',info); end
source = [0 -.7854 0 -2.3562 0 1.5708 .7854];
joints = ros2subscriber(params.node,'/fr3/joint_states','sensor_msgs/JointState',Reliability="besteffort",Depth=1,EnableCallback=false);
fprintf('Returning home with %s...\n',target_object);
goal = sourcing(params);
wait_q(joints,source,goal,'Return home');
fprintf('Pick complete.\n');
end
