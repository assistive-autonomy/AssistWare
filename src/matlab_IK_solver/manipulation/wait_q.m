function q = wait_q(joints,target,goal,stage)
%WAIT_Q Wait for measured arm arrival, optionally including finger positions.
if nargin<3, goal=[]; end
if nargin<4, stage='Joint move'; end
names = cellstr(["fr3_joint"+string(1:7),"fr3_finger_joint"+string(1:2)]);
target = target(:).';
tolerance = [1e-3*ones(1,7) 5e-4 5e-4];
timer = tic;
while toc(timer)<30
    if ~isempty(goal) && any(getStatus(goal)==[5 6])
        [result,~,status] = getResult(goal,'Timeout',2);
        error('%s %s: %s',stage,status,result.error_string);
    end
    state = receive(joints,2);
    [found,index] = ismember(names,state.name);
    if ~all(found), error('Incomplete FR3 joint feedback.'); end
    q = reshape(state.position(index),1,9);
    if all(abs(q(1:numel(target))-target)<=tolerance(1:numel(target))) && ...
            all(abs(state.velocity(index(1:7)))<=.005)
        return
    end
end
if ~isempty(goal) && any(getStatus(goal)==[1 2])
    try
        cancelGoal(goal);
    catch
        % Report the arrival error even if cancellation is unavailable.
    end
end
error('%s timed out: max joint error %.5g, max arm speed %.5g rad/s.', ...
    stage,max(abs(q(1:numel(target))-target)),max(abs(state.velocity(index(1:7)))));
end
