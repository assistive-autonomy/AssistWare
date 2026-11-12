function pre_grasp(params, hand_state)
source = [0 -.7854 0 -2.3562 0 1.5708 .7854];
joints = ros2subscriber(params.node,'/fr3/joint_states','sensor_msgs/JointState',Reliability="besteffort",Depth=1,EnableCallback=false);
if nargin>1
    goal = sourcing(params, hand_state);
else
    goal = sourcing(params);
end
params.q = wait_q(joints,source,goal,'Initial home');
if nargin>1
    params = subscribe_fr3_fast(params.target_object, hand_state);
else
    params = subscribe_fr3_fast(params.target_object);
end
addpath(fullfile(fileparts(mfilename('fullpath')),'..','optimal_MEX_version'));
for attempt = 1:3
    [best_q, best_f] = approach_target_mex(params);
    if best_f>=params.down_penalty, error('No collision-free hand pose within 1 degrees of downward was found.'); end
    if isfield(params,'approach_point') && best_f>.003, error('Release target missed by %.1f mm.',1000*best_f); end
    goal = send_q(best_q, params.send_pose_pub);
    if nargin>1 && strcmp(hand_state,"open")
        target = [best_q(:).' .04 .04];
    else
        target = best_q(:).';
    end
    wait_q(joints,target,goal,'Approach');
    if ~isfield(params,'approach_point'), return; end
    params = subscribe_fr3_fast(params.target_object);
    if params.approach_error<=.003, return; end
    params.lb = max(params.lb,params.q(1:7).'- .1);
    params.ub = min(params.ub,params.q(1:7).'+ .1);
end
error('Release target missed by %.1f mm.',1000*params.approach_error);
end
