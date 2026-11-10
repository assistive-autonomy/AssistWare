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
