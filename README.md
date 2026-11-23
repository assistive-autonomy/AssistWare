# AssistWare

Build once:
```bash
sudo apt install git-lfs
git lfs install
cd ~/AssistWare
git lfs pull
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

In each ROS terminal:
```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
```

Robot connection: enable FCI in Desk; keep this terminal open.
```bash
bash ~/AssistWare/src/hardware_bringup/scripts/start_robot.sh
```

Hardware in another terminal: saved camera calibration, no board needed.
```bash
ros2 launch hardware_bringup hardware.launch.py
ros2 launch hardware_bringup hardware.launch.py robot_state:=false
```

After moving the camera, place the board at its same registered position/orientation. Keep still until `BOARD CALIBRATED`; then remove it if needed.
```bash
ros2 launch hardware_bringup hardware.launch.py recalibrate:=true
```

Simulation only; wait for `FR3 READY` and `SCENE OBJECTS READY`:
```bash
ros2 launch fr3_isaac fr3.launch.py
```

Target following (starts Isaac with Cartesian impedance and both cameras):
```bash
ros2 launch target_following target_following.launch.py
```
Use this instead of the normal simulation launch. Wait for `TARGET FOLLOWING READY`, select **World → target**, press **W**, and drag its arrows. No F2G server or localisation node is needed. [Details](src/target_following/README.md).

F2G server in a separate terminal; wait for `READY`:
```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

Real camera with SAM masks and 6D boxes:
```bash
ros2 launch hardware_bringup hardware.launch.py f2g:=true segmenter:=sam
```

Then launch simulation with F2G. Optional: `segmenter:=yolo` or `segmenter:=sam`; draw cup/infuser boxes in both views.
```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=sam
```

Localisation in another ROS terminal (required for simulation mesh/grasp placement):
```bash
ros2 launch localisation localisation.launch.py type:=sim echo:=true
```
For the real camera:
```bash
ros2 launch localisation localisation.launch.py type:=real echo:=true
```

Ctrl+C stops each launch. Package READMEs contain standalone camera/mask commands.
