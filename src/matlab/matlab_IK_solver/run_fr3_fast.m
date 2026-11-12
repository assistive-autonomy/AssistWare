clc
clear 
clear subscribe_fr3_fast get_hand_pose
close all
addpath(fullfile(fileparts(mfilename('fullpath')),'g_a'));
addpath(fullfile(fileparts(mfilename('fullpath')),'plots'));
addpath(fullfile(fileparts(mfilename('fullpath')),'manipulation'));


% test homing
params = subscribe_fr3_fast(target_object, "open");
goal = testing(params, hand_state);


% pick_and_place('tea_cup')
% pick_and_place('tea_infuser')