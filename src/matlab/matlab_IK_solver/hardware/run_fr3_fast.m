function q = run_fr3_fast(target,hand)
% Home: run_fr3_fast(); general target: run_fr3_fast(q7,'open').
% Omit HAND to preserve the gripper; use run_fr3_fast([],'close') at home.
home=[0 -pi/4 0 -3*pi/4 0 pi/2 pi/4];
if nargin<1 || isempty(target), target=home; end
if nargin<2, hand=[]; end
validateattributes(target,{'numeric'},{'real','finite','vector','numel',7});
target=reshape(double(target),1,7);
if ~isempty(hand), hand=validatestring(hand,{'open','close'}); end
folder = fileparts(mfilename('fullpath'));
previous_folder = pwd; previous_path = path;
cleanup = onCleanup(@() restore_environment(previous_folder,previous_path));
cd(folder);
addpath(fullfile(folder,'manipulation'),'-begin');
clear subscribe_fr3_fast testing send_q wait_q
params = subscribe_fr3_fast();
start = params.q;
steps = 1;
% Recognise home rounded to four decimals, as used by hardware/test.m.
if max(abs(target-home)) <= 5e-5 && max(abs(target-start)) > .49
    steps = ceil(max(abs(target-start))/.45); % Margin below the bridge's 0.5 rad bound.
    fprintf('Returning home in %d measured stages.\n',steps);
end
for step=1:steps
    stage='Hardware move';
    if steps>1, stage=sprintf('Home stage %d/%d',step,steps); end
    if step==steps
        goal=testing(params,target,hand);
    else
        goal=testing(params,start+(step/steps)*(target-start),[]);
    end
    [q,status]=wait_q(params,goal,stage);
    if strcmp(status,'dry_run') && step<steps
        fprintf('Preview: %d home stages planned; only the first was sent for validation.\n',steps);
        return
    end
end
end

function restore_environment(folder,previous_path)
clear subscribe_fr3_fast testing send_q wait_q
cd(folder);
path(previous_path);
end
