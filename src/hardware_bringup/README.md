# Hardware bringup

Build once:
```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to hardware_bringup
```

Normal launch: saved calibration, no board needed.
```bash
source ~/AssistWare/install/setup.bash
ros2 launch hardware_bringup hardware.launch.py
```

After moving the camera: place the board at its **same registered position and orientation**. Keep both still.
```bash
ros2 launch hardware_bringup hardware.launch.py recalibrate:=true
```
Wait for `BOARD CALIBRATED` (~6 seconds). Calibration saves automatically; the board can then be removed.

Mark the board's outline before removing it. Ctrl+C stops everything.
