clc
% best_q=[0 -.7854 0 -2.3562 0 1.5708 .7854];
% send_q(best_q, params.send_pose_pub, hand_state);
% [.7   .9  .8  -1.5 -1.5 .6 -.6]
% [-.7 -.9  -.8 -2.8  1.5  3.14 2.5]
step = 0.05; % Radians per key press/repeat; hold a key to keep moving.
q = keyboard_joints(step);
q
function q = keyboard_joints(step)
node=ros2node('/matlab_fr3_teleop');
pub=ros2publisher(node,'/fr3/arm_position_controller/joint_trajectory','trajectory_msgs/JointTrajectory');
% send_q([],controller_type,Node=node);
joints=ros2subscriber(node,'/fr3/joint_states','sensor_msgs/JointState',Reliability="besteffort",Depth=1);
state=receive(joints,10);
[~,index]=ismember(cellstr("fr3_joint"+string(1:7)),state.name);
q=reshape(state.position(index),1,7);
lb=[-.87337 -1.7737 -2.8907 -3.0321 -2.7965 0.5545 -3.0059]+0.01;
ub=[ .87337  1.7737  2.8907 -0.1618  2.7965 4.5069  3.0059]-0.01;
lb=min(lb,q); ub=max(ub,q); % Include the starting pose without snapping to a bound.
keys='qwertyuasdfghj';
fig=figure('Name','FR3 joint teleoperation','NumberTitle','off', ...
    'MenuBar','none','ToolBar','none','WindowStyle','normal', ...
    'Position',[400 400 620 160],'WindowKeyPressFcn',@move, ...
    'Interruptible','off','BusyAction','cancel');
cleanup=onCleanup(@() delete(fig(isgraphics(fig))));
label=uicontrol(fig,'Style','text','Units','normalized','Position',[0 0 1 1], ...
    'FontName','monospaced','FontSize',12,'String', ...
    {'Hold to increase: q w e r t y u', 'Hold to decrease: a s d f g h j', ...
    sprintf('Step: %g rad | Esc or close: exit',step), ['q: ' sprintf('%.3f  ',q)]});
uiwait(fig);

    function move(~,event)
        if strcmp(event.Key,'escape'), delete(fig); return; end
        if numel(event.Key)~=1 || ~isempty(event.Modifier), return; end
        k=find(keys==event.Key,1);
        if isempty(k), return; end
        j=mod(k-1,7)+1;
        target=q;
        target(j)=min(max(q(j)+step*(1-2*(k>7)),lb(j)),ub(j));
        if target(j)==q(j), return; end
        % send_q(target,controller_type,Node=node);
        send_q(target,pub);
        q=target;
        if isgraphics(label), label.String{end}=['q: ' sprintf('%.3f  ',q)]; end
    end
end

