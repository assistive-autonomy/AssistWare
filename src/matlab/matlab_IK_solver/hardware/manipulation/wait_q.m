function [q,status] = wait_q(params,goal,stage)
% Require matching completion plus fresh measured arm and requested hand arrival.
if nargin<2, goal=[]; end
if nargin<3, stage='Joint move'; end
timeout = 10;
if ~isempty(goal), timeout=goal.duration+100; end
names=params.joint_names;
if ~isempty(goal) && numel(goal.target)==9, names=[names;params.finger_names]; end
tolerance=[.01*ones(1,7) .001 .001];
count=numel(names);
timer = tic;
q = nan(1,count); previous_q=[]; previous_stamp=-Inf;
speed=Inf; last_fresh=0; status='';
completion=containers.Map({'finished'},{isempty(goal)}); % Shared handle owned by cleanup.
cleanup=onCleanup(@() cancel_unfinished(params,completion));
while toc(timer)<timeout
    state = params.joints.LatestMessage;
    fresh = false;
    if ~isempty(state) && numel(state.name)==numel(state.position) && numel(unique(state.name))==numel(state.name)
        [found,index] = ismember(names,state.name);
        now = ros2time(params.node,'now','system');
        stamp = double(state.header.stamp.sec)+double(state.header.stamp.nanosec)/1e9;
        age = double(now.sec)+double(now.nanosec)/1e9-stamp;
        fresh = all(found) && age>=-.05 && age<=.5 && stamp>=previous_stamp;
        if fresh
            measured = reshape(double(state.position(index)),1,count);
            fresh = all(isfinite(measured));
            if fresh
                if numel(state.velocity)==numel(state.name) && all(isfinite(state.velocity(index(1:7))))
                    speed = max(abs(state.velocity(index(1:7))));
                elseif ~isempty(previous_q) && stamp>previous_stamp
                    speed = max(abs(measured(1:7)-previous_q(1:7)))/(stamp-previous_stamp);
                end
                q=measured; previous_q=q; previous_stamp=stamp;
                last_fresh=toc(timer);
            end
        end
    end
    if isempty(goal)
        if fresh, return; end
    else
        message = params.status.LatestMessage;
        if ~isempty(message) && ~isempty(message.data)
            result = jsondecode(message.data);
            if isfield(result,'id') && strcmp(result.id,goal.id)
                status = char(result.status);
                if any(strcmp(status,{'failed','rejected','canceled'}))
                    completion('finished')=true; %#ok<NASGU> This command already terminated or was rejected.
                    error('fr3:hardware:CommandFailed','%s %s: %s',stage,status,result.message);
                end
                if strcmp(status,'dry_run') && fresh
                    completion('finished')=true; %#ok<NASGU> Cleanup observes this shared handle.
                    fprintf('Dry run validated: %s. No robot motion requested.\n',result.message);
                    return
                end
            end
        end
        if strcmp(status,'succeeded') && fresh && all(abs(q-goal.target)<=tolerance(1:count)) && speed<=.01
            completion('finished')=true; %#ok<NASGU> Cleanup observes this shared handle.
            fprintf('%s complete: max arm error %.4g rad.\n',stage,max(abs(q(1:7)-goal.target(1:7))));
            return
        end
        if toc(timer)-last_fresh>1
            error('fr3:hardware:FeedbackLost','%s: measured arm feedback is missing or stale.',stage);
        end
    end
    pause(.02);
end
if isempty(goal)
    error('fr3:hardware:FeedbackMissing','No fresh complete seven-joint hardware feedback.');
end
error('fr3:hardware:Timeout','%s timed out (bridge status "%s"); measured arrival was not verified.',stage,status);
end

function cancel_unfinished(params,completion)
% Captured handles stay valid during error/Ctrl+C cleanup.
if completion('finished'), return; end
try
    if ~isServerAvailable(params.cancel)
        warning('fr3:hardware:CancelUnavailable','Cancellation service is unavailable; check the robot.');
        return
    end
    response=call(params.cancel,'Timeout',3);
    fprintf('Cancellation response: %s\n',response.message);
catch exception
    warning('fr3:hardware:CancelFailed','Cancellation request failed: %s',exception.message);
end
end
