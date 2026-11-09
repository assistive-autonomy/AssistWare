function [success,info] = func2(target_object)
params = subscribe_fr3_fast(target_object);
fprintf('Home and approach...\n');
pre_grasp(params);
[success,info] = release(params);
if ~success, error('Release failed: %s',info); end
end
