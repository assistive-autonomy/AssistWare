node = ros2node("/matlab_fr3");
description_sub = ros2subscriber(node,"/fr3/robot_description","std_msgs/String",Durability="transientlocal",Depth=1);
description = receive(description_sub);
urdf = regexprep(strrep(description.data,'file://',''),'<visual\b[^>]*>[\s\S]*?</visual>','');
files = unique(regexp(urdf,'(?<=filename=")[^"]+\.obj','match'));
for k = 1:numel(files)
    mesh = readSurfaceMesh(files{k});
    stlwrite(triangulation(double(mesh.Faces),double(mesh.Vertices)),[files{k} '.stl']);
    urdf = strrep(urdf,files{k},[files{k} '.stl']);
end
warning_state = warning("off","robotics:robotmanip:joint:ResettingHomePosition");
robot = importrobot(urdf);
warning(warning_state);
robot.Gravity = [0 0 -9.81];
topics = ["joint_states","dynamic_joint_states","object_names","object_poses","object_box_poses","object_grasp_poses","object_dimensions","object_meshes"];
for k = 1:numel(topics)
    subscribers.(topics(k)) = ros2subscriber(node,"/fr3/"+topics(k),Reliability="besteffort",Depth=1);
    data.(topics(k)) = receive(subscribers.(topics(k)));
end
configuration = homeConfiguration(robot);
for k = 1:numel(configuration)
    configuration(k).JointPosition = data.joint_states.position(strcmp(data.joint_states.name,configuration(k).JointName));
end
links = robot.Bodies;
link_names = string(cellfun(@(b)b.Name,links,UniformOutput=false));
mass = cellfun(@(b)b.Mass,links);
center_of_mass = cell2mat(cellfun(@(b)b.CenterOfMass(:),links,UniformOutput=false))';
inertia = cell2mat(cellfun(@(b)b.Inertia(:),links,UniformOutput=false))';
link_offsets = cell2mat(cellfun(@(b)b.Joint.JointToParentTransform(1:3,4),links,UniformOutput=false))';
link_lengths = vecnorm(link_offsets,2,2);
joint_limits = cell2mat(cellfun(@(b)b.Joint.PositionLimits(:),links,UniformOutput=false))';
object_names = jsondecode(data.object_names.data);
object_dimensions = reshape(data.object_dimensions.data,3,[])';
