function q = wait_q(joints,target,goal,stage)
%WAIT_Q Wait for measured arm arrival, optionally including finger positions.
if nargin<3, goal=[]; end
if nargin<4, stage='Joint move'; end
names = cellstr(["fr3_joint"+string(1:7),"fr3_finger_joint"+string(1:2)]);
target = target(:).';
tolerance = [1e-3*ones(1,7) 5e-4 5e-4];
window = zeros(0,8);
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
    stamp = double(state.header.stamp.sec)+1e-9*double(state.header.stamp.nanosec);
    if ~isempty(window) && stamp<window(end,1), window = zeros(0,8); end
    window(end+1,:) = [stamp q(1:7)];
    first = find(window(:,1)<=stamp-.1,1,'last');
    if ~isempty(first), window = window(first:end,:); end
    arm_range = max(window(:,2:8),[],1)-min(window(:,2:8),[],1);
    if all(abs(q(1:numel(target))-target)<=tolerance(1:numel(target))) && ...
            stamp-window(1,1)>=.1 && all(arm_range<=5e-4)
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
error('%s timed out: max joint error %.5g, max arm position range %.5g rad.', ...
    stage,max(abs(q(1:numel(target))-target)),max(arm_range));
end
