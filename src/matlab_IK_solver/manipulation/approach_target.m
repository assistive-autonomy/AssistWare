function [best_q, best_f] = approach_target(params)
params.pop_size = 500;
params.gen_num = 200;
[best_q,best_f] = ga_opt(params);

