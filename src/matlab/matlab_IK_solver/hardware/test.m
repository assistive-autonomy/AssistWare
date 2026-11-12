clc
clear all
close all
q7 = [0 -.7854 0 -2.3562 0 1.5708 .7854];
% run_fr3_fast(q7,'open')   % Seven joint angles, then open.
run_fr3_fast(q7,'close')  % Seven joint angles, then close.
% run_fr3_fast(q7)          % Preserve gripper.
% run_fr3_fast()            % Home; preserve gripper.