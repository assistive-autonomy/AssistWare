clc
clear 
clear subscribe_fr3_fast get_hand_pose send_q sourcing grasp
close all
addpath(fullfile(fileparts(mfilename('fullpath')),'g_a'));
addpath(fullfile(fileparts(mfilename('fullpath')),'plots'));
addpath(fullfile(fileparts(mfilename('fullpath')),'manipulation'));

test_homing = true; % Set false to run pick-and-place for both objects.
if test_homing
    target_object = 'tea_cup';
    hand_state = "open";
    params = subscribe_fr3_fast(target_object, "open");
    goal = testing(params, hand_state);
else
    pick_and_place('tea_cup')
    pick_and_place('tea_infuser')
end
