# Localisation

Convert each F2G estimate to world coordinates using its captured camera pose:
`T_world_object = T_world_optical × T_camera_object`.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select f2g localisation
source install/setup.bash
ros2 launch localisation localisation.launch.py echo:=true
```

F2G input: `/f2g/predictions` (`std_msgs/String`, JSON), containing `camera`, capture
`stamp`, `T_world_optical`, and `objects` with each object's `T_cam_obj`.

Keep the F2G server in terminal 1 and
`ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=sam` in terminal 2.
Restart an older Isaac launch once after building the prediction bridge.
Draw the cup and infuser boxes once in each camera. Both streams stay active.

Outputs: `/f2g_camera/object_poses` and `/f2g_clair/object_poses` (`PoseArray`).
Both use `world`, the original capture timestamp, and the full order from
`/fr3/object_names`. Only `tea_cup` and `tea_infuser` are estimated; other or missing
objects have seven NaN values. After two seconds without an estimate, that
camera publishes NaNs once, retaining its last capture timestamp.

`/rgbd_ptc_camera/object_poses` and `/rgbd_ptc_calir/object_poses` publish the
masked visible-surface centroids from Camera and Clair simultaneously
(`calir` is the requested topic spelling). Both use `/rgbd_ptc/observations` (`std_msgs/String`, JSON):
each object's `sum_xyz_cam / point_count`, transformed by `T_world_optical`.
Its quaternion is always NaN; it estimates position only, not the object's full
centre or orientation. Each stream uses the same object order and expires
independently after two seconds, retaining its own capture timestamp.
The two views are never fused. These outputs need active Isaac capture and masks,
but works without the F2G server and never uses Isaac object poses.

`echo:=true` prints Isaac, Camera, Clair, RGBD(camera), and RGBD(clair) once per second.
Age means wall time since receipt. Isaac poses are used only for this comparison,
never to fill estimates. F2G's canonical frame can differ from the USD pivot, so
position differences are diagnostic and orientations may differ.

In the first static check, estimates differed from Isaac pivots by 5–8 cm,
mostly in Z; differences from Isaac geometry centres were 6–15 mm. These are
sample results, not an accuracy guarantee or an asset-frame calibration.
