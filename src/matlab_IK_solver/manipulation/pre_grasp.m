function pre_grasp(params, hand_state)
source = [0 -.7854 0 -2.3562 0 1.5708 .7854];
joints = ros2subscriber(params.node,'/fr3/joint_states','sensor_msgs/JointState',Reliability="besteffort",Depth=1,EnableCallback=false);
goal = sourcing(params, hand_state);
params.q = wait_q(joints,source,goal,'Initial home');
addpath(fullfile(fileparts(mfilename('fullpath')),'..','optimal_MEX_version'));
[best_q, best_f] = approach_target_mex(params);
if best_f>=params.down_penalty, error('No collision-free hand pose within 1 degrees of downward was found.'); end
goal = send_q(best_q, params.send_pose_pub);
wait_q(joints,[best_q(:).' .04*strcmp(hand_state,"open")*[1 1]],goal,'Approach');
end
