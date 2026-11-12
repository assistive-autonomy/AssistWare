clc
clear 
clear subscribe_fr3_fast get_hand_pose send_q sourcing grasp
close all
addpath(fullfile(fileparts(mfilename('fullpath')),'g_a'));
addpath(fullfile(fileparts(mfilename('fullpath')),'plots'));
addpath(fullfile(fileparts(mfilename('fullpath')),'manipulation'));

pick_and_place('tea_cup')
pick_and_place('tea_infuser')



