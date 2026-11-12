# Localisation

Build once:
```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to hardware_bringup localisation
```

With the corresponding simulation or hardware bringup running, use another ROS terminal:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch localisation localisation.launch.py type:=sim echo:=true
```
```bash
ros2 launch localisation localisation.launch.py type:=real echo:=true
```

Both modes use world-frame `PoseArray` messages in metres, ordered by `fr3_isaac/config/bringup.yaml`. Real mode provides camera F2G and RGB-D; the other four sources are NaN. RGB-D orientation is NaN. The existing `/rgbd_ptc_calir/object_poses` spelling is preserved.

Stabilised outputs: `/tea_cup_pose`, `/tea_infuser_pose` (`PoseStamped`, world). An eight-capture window locks stationary poses; the infuser uses an upright table-contact prior. Both real-camera box views use these poses while localisation runs and restore raw F2G within 0.6 seconds after it stops.

Omit `echo:=true` for quiet output. `type:=sim` is the default. Ctrl+C stops localisation.

In simulation, Isaac publishes `/fr3/object_poses` and localisation relays it on
`/isaac_camera/object_poses`. The FR3 scene node subscribes to that relay to place
the known planning meshes, boxes and grasp points on `/fr3/object_meshes`,
`/fr3/object_box_poses` and `/fr3/object_grasp_poses`. Grasp offsets stay local to
each model; world positions follow the incoming XYZ and quaternion. No physical
USD object is moved. Missing/invalid poses or two seconds without a new capture
give NaN targets and remove the planning mesh.

Choose another input with `ros2 launch fr3_isaac fr3.launch.py object_pose_topic:=/your/object_poses`.
It must use `world`, metres, `/fr3/object_names` order, and the same object-root
frames as the models. F2G canonical frames need alignment first; RGB-D centroids
alone have no orientation. For standalone bringup without localisation, select
`object_pose_topic:=/fr3/object_poses`.
