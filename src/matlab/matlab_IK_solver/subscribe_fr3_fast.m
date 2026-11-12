function params = subscribe_fr3_fast(target_object, hand_state)
persistent node joints object_poses object_meshes model joint_index
if isempty(model)
    node = ros2node("/matlab_fr3_fast");
    joints = ros2subscriber(node,"/fr3/joint_states","sensor_msgs/JointState",Reliability="besteffort",Depth=1);
    object_poses = ros2subscriber(node,"/fr3/object_poses","geometry_msgs/PoseArray",Reliability="besteffort",Depth=1,EnableCallback=false);
    object_meshes = ros2subscriber(node,"/fr3/object_meshes","visualization_msgs/MarkerArray",Reliability="besteffort",Depth=1,EnableCallback=false);
    description_sub = ros2subscriber(node,"/fr3/robot_description","std_msgs/String",Durability="transientlocal",Depth=1);
    description = receive(description_sub);
    urdf = regexprep(strrep(description.data,'file://',''),'<visual[^>]*>[\s\S]*?</visual>','');
    collisions = regexp(urdf,'<collision[^>]*>[\s\S]*?</collision>','match');
    for k = 1:numel(collisions)
        file = regexp(collisions{k},'filename="([^"]+)"','tokens','once');
        if ~isempty(file)
            text = fileread(file{1});
            v = sscanf(strjoin(regexp(text,'(?m)^v [^\r\n]+','match')),'v %f %f %f ',[3 Inf])';
            low = min(v); high = max(v);
            box = sprintf('<collision><origin xyz="%.9g %.9g %.9g"/><geometry><box size="%.9g %.9g %.9g"/></geometry></collision>',[(low+high)/2 high-low]);
            urdf = strrep(urdf,collisions{k},box);
        end
    end
    urdf = strrep(strrep(urdf,'<collision','<visual'),'</collision>','</visual>');
    warning_state = warning("off","robotics:robotmanip:joint:ResettingHomePosition");
    robot = importrobot(urdf);
    warning(warning_state);
    % Isaac exports this FR3 from its joint-limit-clamped zero pose.
    for k = 1:numel(robot.Bodies)
        joint = robot.Bodies{k}.Joint;
        if strcmp(joint.Type,'revolute')
            offset = min(max(0,joint.PositionLimits(1)),joint.PositionLimits(2));
            if offset~=0, setFixedTransform(joint,joint.JointToParentTransform*axang2tform([joint.JointAxis -offset])); end
        end
    end
    clear get_hand_pose
    configuration = homeConfiguration(robot);
    state = receive(joints);
    [~,joint_index] = ismember({configuration.JointName},state.name);
    robot.DataFormat = "row";
    robot.Gravity = [0 0 -9.81];
    model = struct;
    model.robot = robot;
    model.boxes = {}; model.frames = []; model.faces = [];
    cube = [-1 -1 -1;1 -1 -1;1 1 -1;-1 1 -1;-1 -1 1;1 -1 1;1 1 1;-1 1 1]/2;
    faces = [1 2 3 4;5 6 7 8;1 2 6 5;2 3 7 6;3 4 8 7;4 1 5 8];
    bodies = [{robot.Base},robot.Bodies];
    for k = 1:numel(bodies)
        boxes = getVisual(bodies{k});
        for j = 1:numel(boxes)
            v = boxes(j).Triangulation.Points.*boxes(j).Scale;
            low = min(v); high = max(v);
            model.boxes{end+1} = [cube.*(high-low)+(low+high)/2 ones(8,1)]*boxes(j).Tform';
            model.frames(end+1) = find(strcmp(robot.FrameNames,bodies{k}.Name));
            model.faces = [model.faces;faces+8*(numel(model.boxes)-1)];
        end
    end
end
params = model;
params.node = node;
params.target_object = target_object;
state = receive(joints,10);
params.q = reshape(state.position(joint_index),1,[]);
params.fingers = params.q(8:9);
params.object_poses = receive(object_poses,10);
params.object_meshes = receive(object_meshes,10);



target_id = find(strcmp({params.object_meshes.markers.ns},target_object),1);
if isempty(target_id), error('Target "%s" not found. Available objects: %s',target_object,strjoin({params.object_meshes.markers.ns},', ')); end
box_sub = ros2subscriber(params.node,'/fr3/object_box_poses','geometry_msgs/PoseArray',Reliability="besteffort",Depth=1,EnableCallback=false);
size_sub = ros2subscriber(params.node,'/fr3/object_dimensions','std_msgs/Float64MultiArray',Reliability="besteffort",Depth=1,EnableCallback=false);
box_msg = receive(box_sub,10); size_msg = receive(size_sub,10);
if ~strcmp(box_msg.header.frame_id,'world') || numel(box_msg.poses)~=numel(params.object_meshes.markers)
    error('fr3:localisationUnavailable','Waiting for matching world-frame localisation geometry.');
end
b = box_msg.poses(target_id); o = b.orientation;
require_pose(params.object_meshes.markers(target_id),b,target_object);
R = quat2rotm([o.w o.x o.y o.z]); centre = [b.position.x b.position.y b.position.z];
box_size = reshape(size_msg.data,3,[]);
cube = [-1 -1 -1;1 -1 -1;1 1 -1;-1 1 -1;-1 -1 1;1 -1 1;1 1 1;-1 1 1]/2;
params.target_colbox = (cube.*box_size(:,target_id).')*R.'+centre;
[~,up] = max(abs(R(3,:)));
params.target = centre+sign(R(3,up))*box_size(up,target_id)/2*R(:,up).'; % Upper-face centre.



plate_id = find(strcmp({params.object_meshes.markers.ns},'plate'),1);
if isempty(plate_id), error('fr3:localisationUnavailable','Waiting for the plate mesh from localisation.'); end
b = box_msg.poses(plate_id); o = b.orientation;
require_pose(params.object_meshes.markers(plate_id),b,'plate');
params.plate_colbox = (cube.*box_size(:,plate_id).')*quat2rotm([o.w o.x o.y o.z]).'+[b.position.x b.position.y b.position.z];


controller = ros2svcclient(params.node,'/fr3/select_controller/position','std_srvs/Trigger');
waitForServer(controller,'Timeout',10);
response = call(controller,'Timeout',10);
if ~response.success, error('%s',response.message); end
params.send_pose_pub=ros2publisher(params.node,'/fr3/arm_position_controller/joint_trajectory','trajectory_msgs/JointTrajectory');
% params.lb = [-.87337 -1.7737 -2.8907 -3.0321 -2.7965 .5545 -3.0059].' + .01;
% params.ub = [ .87337  1.7737  2.8907  -.1618  2.7965 4.5069 3.0059].' - .01;

params.lb = [-.7    -.9    -.8907  -2.8   -1.5  .6   -.6].' + .01;
params.ub = [ .7    .9      .8907  -1.5   1.5  3.14  2.5].' - .01;
joint4 = getBody(params.robot,'fr3_link4');
params.lb(4) = joint4.Joint.PositionLimits(1)+.01;


if nargin>1, params.fingers = .04*strcmp(hand_state,"open")*[1 1]; end
if startsWith(target_object,'release_')
    % Aim the held object's bottom at the release cube.
    held = erase(target_object,'release_');
    held_id = find(strcmp({params.object_meshes.markers.ns},held),1);
    if isempty(held_id), error('fr3:localisationUnavailable','Waiting for the held-object mesh from localisation.'); end
    m = params.object_meshes.markers(held_id);
    require_pose(m,m.pose,held);
    if isempty(m.points), error('fr3:localisationUnavailable','Held-object mesh has no points.'); end
    o = m.pose.orientation; p = m.pose.position; v = m.points(1);
    bottom = quat2rotm([o.w o.x o.y o.z])*[v.x;v.y;v.z]+[p.x;p.y;p.z];
    params.approach_error = norm(bottom-params.target(:));
    T = getTransform(params.robot,params.q,'fr3_link7');
    params.approach_point = T(1:3,1:3).'*(bottom-T(1:3,4));
    params.safe_margin = .005;
end

V0 = get_hand_pose(params,zeros(1,9));
T0 = getTransform(params.robot,zeros(1,9),'fr3_hand_tcp');
params.down_axis = (V0([2 4 5],:)-V0(1,:)).' \ T0(1:3,3);
params.down_cos = -cosd(1);
params.down_penalty = 1+norm(params.target)+2*sum(cellfun(@(b)norm(b.Joint.JointToParentTransform(1:3,4))+norm(b.Joint.ChildToJointTransform(1:3,4)),params.robot.Bodies))+norm(mean(V0(1:8,:),1));


end

function require_pose(marker,pose,name)
p = pose.position; q = pose.orientation;
values = [p.x p.y p.z q.x q.y q.z q.w];
if marker.action~=0 || any(~isfinite(values)) || norm(values(4:7))<1e-12
    error('fr3:localisationUnavailable','%s pose is unavailable. Keep localisation running and wait for valid geometry.',name);
end
end
