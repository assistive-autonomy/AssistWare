function plot_endeffect_trg(target)

face = [1 2 3 4;5 6 7 8;1 2 6 5;2 3 7 6;3 4 8 7;4 1 5 8];
face = [face;face+8;face+16];
params = subscribe_fr3_fast(target);
h = plot_fr3_fast(params);
lite_vertices = get_hand_pose(params,params.q);
figure
lite_hand_plot = patch(Faces=face,Vertices=lite_vertices,FaceColor=[0.2 0.8 0.3],EdgeColor=[0.1 0.25 0.1],FaceLighting="flat");
axis equal
lite_full_axes = ancestor(h,'axes');
axis([lite_full_axes.XLim lite_full_axes.YLim lite_full_axes.ZLim]);
grid on
view(3)
camlight headlight
patch(Parent=lite_hand_plot.Parent,Faces=face(1:6,:),Vertices=params.target_colbox,FaceColor=[1 0 0],FaceAlpha=0.25);
