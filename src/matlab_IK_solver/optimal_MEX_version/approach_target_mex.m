function [best_q,best_f] = approach_target_mex(params)
%APPROACH_TARGET_MEX Native version of approach_target: 500 candidates, 200 generations.
% Run build_approach_target_mex once after changing the native source.
% The first call initializes the geometry cache. Native random sampling means
% joint solutions can differ from MATLAB while using the same fitness.
if exist('approach_target_native','file')~=3, build_approach_target_mex; end
[cache,inputs] = prepare_approach_target_mex(params);
[best_q,best_f] = approach_target_native(cache,inputs);
end
