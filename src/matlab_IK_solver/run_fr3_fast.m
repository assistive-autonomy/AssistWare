clc
clear 
clear subscribe_fr3_fast get_hand_pose
close all
addpath(fullfile(fileparts(mfilename('fullpath')),'g_a'));
addpath(fullfile(fileparts(mfilename('fullpath')),'plots'));
addpath(fullfile(fileparts(mfilename('fullpath')),'manipulation'));



target_object = 'tea_infuser';
% hand_state = "open"; % "open" or "close".
% params = subscribe_fr3_fast(target_object, hand_state);
% plot_fr3_fast(params);

[success,info] = func1(target_object);


