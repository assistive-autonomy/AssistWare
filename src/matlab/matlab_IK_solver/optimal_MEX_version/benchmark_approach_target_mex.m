function report = benchmark_approach_target_mex(params,trials)
%BENCHMARK_APPROACH_TARGET_MEX Compare native fitness, solutions and warm time.
%   report = benchmark_approach_target_mex(params,10) never sends robot commands.
%   Compilation and geometry setup are excluded from the reported warm times.
if nargin<2, trials = 10; end
folder = fileparts(mfilename('fullpath'));
addpath(folder,fileparts(folder),fullfile(fileparts(folder),'g_a'));
state = rng; restore_rng = onCleanup(@()rng(state));
if exist('approach_target_native','file')~=3, build_approach_target_mex; end
rng(1701);
P = params.lb+(params.ub-params.lb).*rand(7,1000);
P(:,1) = params.q(1:7).';
[q,~] = approach_target_mex(params);
P(:,2:101) = min(max(q.'+1e-3*randn(7,100),params.lb),params.ub);
report.fitness_max_error = 0; report.constraint_max_error = 0;
for variant = 1:6
    p = params;
    switch variant
        case 2, p.target = params.target+[.005 -.007 .003];
        case 3, p.fingers = [.02 .035];
        case 4, p.down_cos = -cosd(5); p.plate_colbox(:,3) = p.plate_colbox(:,3)-.015;
        case 5
            p.q(1:7) = q; p.lb = max(params.lb,q.'-.1); p.ub = min(params.ub,q.'+.1);
        case 6
            frame_names = p.robot.FrameNames(p.frames);
            ids = find(strcmp(frame_names,'fr3_hand'));
            for k = ids, p.boxes{k}(:,1:3) = p.boxes{k}(:,1:3)+[.002 -.001 .003]; end
            clear fitness prepare_approach_target_mex
    end
    [cache,inputs] = prepare_approach_target_mex(p);
    [f,c] = fitness(P,p);
    [native_f,native_c] = approach_target_native(cache,inputs,P);
    assert(isequal(size(f),size(native_f)) && isequal(size(c),size(native_c)));
    assert(isequal(isinf(f),isinf(native_f)) && ~any(isnan(native_f)));
    finite = isfinite(f);
    if any(finite), report.fitness_max_error = max(report.fitness_max_error,max(abs(f(finite)-native_f(finite)),[],'all')); end
    report.constraint_max_error = max(report.constraint_max_error,max(abs(c-native_c),[],'all'));
end
assert(report.fitness_max_error<1e-11 && report.constraint_max_error<1e-11);
clear fitness prepare_approach_target_mex
[cache,inputs] = prepare_approach_target_mex(params);
must_error(@()approach_target_native(single(cache),inputs));
must_error(@()approach_target_native(cache,inputs(1:end-1)));
must_error(@()approach_target_native(cache,inputs,zeros(6,2)));
must_error(@()approach_target_native(cache,inputs,complex(zeros(7,2),ones(7,2))));
% Warm both implementations before measuring repeated complete solves.
[~,~] = approach_target(params); [~,~] = approach_target_mex(params);
report.matlab_seconds = zeros(trials,1); report.mex_seconds = zeros(trials,1);
report.matlab_error_m = zeros(trials,1); report.mex_error_m = zeros(trials,1);
report.mex_constraints = zeros(trials,2); report.mex_q = zeros(trials,7);
for seed = 1:trials
    rng(seed);
    timer = tic; [~,f] = approach_target(params); report.matlab_seconds(seed) = toc(timer);
    report.matlab_error_m(seed) = f;
    rng(seed);
    timer = tic; [q,f] = approach_target_mex(params); report.mex_seconds(seed) = toc(timer);
    [reference_f,c] = fitness(q.',params);
    assert(isequal(size(q),[1 7]) && isscalar(f) && isfinite(f));
    assert(all(q.'>=params.lb & q.'<=params.ub) && all(c<=1e-11));
    assert(f<params.down_penalty && abs(f-reference_f)<1e-11);
    report.mex_error_m(seed) = f; report.mex_constraints(seed,:) = c; report.mex_q(seed,:) = q;
    fprintf('seed=%2d MATLAB %.6f s / %.6f mm; MEX %.6f s / %.6f mm\n',seed,...
        report.matlab_seconds(seed),1000*report.matlab_error_m(seed),report.mex_seconds(seed),1000*f);
end
report.speedup = median(report.matlab_seconds)/median(report.mex_seconds);
fprintf('Fitness max error %.3g, constraints %.3g; median MATLAB %.6f s, MEX %.6f s, %.2fx faster.\n',...
    report.fitness_max_error,report.constraint_max_error,median(report.matlab_seconds),median(report.mex_seconds),report.speedup);
fprintf('Worst MEX midpoint distance %.6f mm; all returned poses satisfy the current bounds and constraints.\n',...
    1000*max(report.mex_error_m));
end

function must_error(call)
try
    [~,~] = call();
catch
    return
end
error('fr3:mex:validation','Malformed native input was accepted.');
end
