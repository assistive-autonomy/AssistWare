function [success,info] = grasp(params,target_object)
%GRASP Reach the published position facing down, then confirm finger contact.
% [success,info] = grasp(params,target_object); call after pre_grasp.
% INFO is the grasp service's contact/width JSON, or a failure reason.
persistent node names poses tcp pub mode grip object
success = false; current = [];
try
    if isempty(node) || node~=params.node
        names = ros2subscriber(params.node,'/fr3/object_names','std_msgs/String',Depth=1,EnableCallback=false);
        poses = ros2subscriber(params.node,'/fr3/object_grasp_poses','geometry_msgs/PoseArray',Depth=1,EnableCallback=false);
        tcp = ros2subscriber(params.node,'/fr3/cartesian_impedance/current_pose','geometry_msgs/PoseStamped',Reliability="besteffort",Depth=1,EnableCallback=false);
        pub = ros2publisher(params.node,'/fr3/cartesian_impedance/target_pose','geometry_msgs/PoseStamped',Depth=1);
        mode = ros2svcclient(params.node,'/fr3/select_controller/cartesian','std_srvs/Trigger');
        grip = []; object = ''; node = params.node;
    end
    list = receive(names,3); targets = receive(poses,3);
    list = jsondecode(list.data); id = find(strcmp(list,target_object),1);
    if isempty(id) || numel(list)~=numel(targets.poses), error('Grasp target "%s" is missing or pose/name counts differ.',target_object); end
    if ~strcmp(targets.header.frame_id,'world'), error('Expected world-frame grasp poses.'); end
    goal = targets.poses(id); p = goal.position; o = goal.orientation;
    target = [p.x p.y p.z]; q = [o.w o.x o.y o.z]; q = q/norm(q);
    if any(~isfinite([target q])), error('Invalid grasp pose.'); end
    if isempty(grip) || ~strcmp(object,target_object)
        grip = ros2svcclient(params.node,['/fr3/grasp/' char(target_object)],'std_srvs/Trigger');
        object = target_object;
    end
    waitForServer(grip,'Timeout',3); waitForServer(mode,'Timeout',3);
    response = call(mode,'Timeout',5);
    if ~response.success, info = response.message; return; end
    current = receive(tcp,2); p = current.pose.position;
    % Infuser yaw is free: choose the nearest downward orientation.
    % The cup keeps its published alignment relative to the handle.
    o = current.pose.orientation;
    if strcmp(target_object,'tea_infuser') && hypot(o.x,o.y)>1e-8
        q = [0 o.x o.y 0]/hypot(o.x,o.y);
    end
    goal.orientation.w = q(1); goal.orientation.x = q(2);
    goal.orientation.y = q(3); goal.orientation.z = q(4);
    command = ros2message(pub); command.header = targets.header;
    % Align above the object first; respect the controller's 15 cm / 60 deg limits.
    waypoints = [[p.x;p.y;p.z],target.'];
    timeout = 20;
    if strcmp(target_object,'tea_cup')
        timeout = 60; % A large yaw change can take several simulation seconds.
        above = target; above(3) = max(p.z,target(3)+.04);
        waypoints = [[p.x;p.y;p.z],above.',target.'];
    end
    for position = waypoints
        timer = tic;
        while true
            p = current.pose.position; o = current.pose.orientation;
            p = [p.x p.y p.z]; u = [o.w o.x o.y o.z]; u = u/norm(u);
            if dot(u,q)<0, u = -u; end
            angle = 2*acos(min(1,dot(u,q))); delta = position.'-p;
            if norm(delta)<=.002 && angle<=deg2rad(2), break; end
            if toc(timer)>timeout, error('Cartesian grasp pose was not reached within %g seconds.',timeout); end
            p = p+min(1,.14/norm(delta))*delta; v = q;
            if angle>deg2rad(55)
                a = angle/2; s = deg2rad(55)/angle;
                v = (sin((1-s)*a)*u+sin(s*a)*q)/sin(a);
            end
            command.pose.position.x = p(1); command.pose.position.y = p(2); command.pose.position.z = p(3);
            command.pose.orientation.w = v(1); command.pose.orientation.x = v(2);
            command.pose.orientation.y = v(3); command.pose.orientation.z = v(4);
            send(pub,command);
            current = receive(tcp,2);
        end
    end
    command.pose = goal; send(pub,command);
    response = call(grip,'Timeout',30);
    success = response.success; info = response.message;
catch err
    info = err.message;
    if ~isempty(current)
        try
            send(pub,current); % Hold the last measured pose on failure.
        catch hold_err
            info = [info '; pose hold failed: ' hold_err.message];
        end
    end
end
end
