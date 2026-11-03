show(robot,configuration,Visuals="off",Collisions="on",Frames="off");
hold on
for k = 1:numel(data.object_meshes.markers)
    m = data.object_meshes.markers(k);
    p = m.pose.position; q = m.pose.orientation;
    vertices = [[m.points.x]' [m.points.y]' [m.points.z]'];
    vertices = (vertices.*[m.scale.x m.scale.y m.scale.z])*quat2rotm([q.w q.x q.y q.z])' + [p.x p.y p.z];
    patch(Faces=reshape(1:size(vertices,1),3,[])',Vertices=vertices,FaceColor=[m.color.r m.color.g m.color.b],EdgeColor="none");
end
axis equal
view(3)
hold off
