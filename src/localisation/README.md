# Localisation

Build once:
```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select f2g localisation
```

With F2G simulation running, in another ROS terminal:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch localisation localisation.launch.py echo:=true
```

Omit `echo:=true` for quiet output. Ctrl+C stops localisation.
