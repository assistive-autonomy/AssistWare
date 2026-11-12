function pick_and_place(target_object)
func1(target_object);
release_object = ['release_' char(target_object)];
func2(release_object);
params = subscribe_fr3_fast(release_object, "open");
goal = sourcing(params);
joints = ros2subscriber(params.node,'/fr3/joint_states','sensor_msgs/JointState',Reliability="besteffort",Depth=1,EnableCallback=false);
wait_q(joints,[0 -.7854 0 -2.3562 0 1.5708 .7854 .04 .04],goal,'Final home');
end
