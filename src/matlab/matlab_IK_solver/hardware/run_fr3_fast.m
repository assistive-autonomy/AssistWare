function q = run_fr3_fast(target,hand)
% Home: run_fr3_fast(); general target: run_fr3_fast(q7,'open').
% Omit HAND to preserve the gripper; use run_fr3_fast([],'close') at home.
if nargin<1 || isempty(target), target=[0 -pi/4 0 -3*pi/4 0 pi/2 pi/4]; end
if nargin<2, hand=[]; end
folder = fileparts(mfilename('fullpath'));
previous_folder = pwd; previous_path = path;
cleanup = onCleanup(@() restore_environment(previous_folder,previous_path));
cd(folder);
addpath(fullfile(folder,'manipulation'),'-begin');
clear subscribe_fr3_fast testing send_q wait_q
params = subscribe_fr3_fast();
goal = testing(params,target,hand);
q = wait_q(params,goal,'Hardware move');
end

function restore_environment(folder,previous_path)
clear subscribe_fr3_fast testing send_q wait_q
cd(folder);
path(previous_path);
end
