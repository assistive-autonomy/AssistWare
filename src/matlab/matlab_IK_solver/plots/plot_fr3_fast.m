function h = plot_fr3_fast(params,h)
transforms = getTransform(params.robot,params.q);
vertices = zeros(8*numel(params.boxes),3);
for k = 1:numel(params.boxes)
    T = transforms{params.frames(k)};
    vertices(8*k-7:8*k,:) = params.boxes{k}*T(1:3,:)';
end
if nargin == 1
    figure
    h = patch(Faces=params.faces,Vertices=vertices,FaceColor=[0.2 0.8 0.3],EdgeColor=[0.1 0.25 0.1],FaceLighting="flat");
    axis equal
    grid on
    view(3)
    camlight headlight
end
h.Vertices = vertices;
markers = params.object_meshes.markers;
object_plots = h.UserData;
if numel(object_plots) ~= numel(markers)
    delete(object_plots(isgraphics(object_plots)));
    object_plots = gobjects(numel(markers),1);
end
for k = 1:numel(markers)
    m = markers(k);
    v = reshape([m.points.x m.points.y m.points.z],[],3);
    v = v.*[m.scale.x m.scale.y m.scale.z];
    p = m.pose.position; o = m.pose.orientation;
    q = [o.w o.x o.y o.z];
    v = v*quat2rotm(q/norm(q)).' + [p.x p.y p.z];
    if ~isgraphics(object_plots(k))
        object_plots(k) = patch(Parent=h.Parent,EdgeColor="none",FaceLighting="flat");
    end
    set(object_plots(k),'Faces',reshape(1:size(v,1),3,[]).','Vertices',v, ...
        'FaceColor',[m.color.r m.color.g m.color.b],'FaceAlpha',m.color.a);
end
h.UserData = object_plots;
drawnow limitrate
end
