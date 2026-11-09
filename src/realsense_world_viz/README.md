# RealSense camera calibration

Camera only, using saved calibration; no board needed:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch realsense_world_viz world_cloud.launch.py calibration:=board
```

After moving the camera, place the board at its same registered position and orientation:
```bash
ros2 launch realsense_world_viz world_cloud.launch.py calibration:=board recalibrate:=true
```
Keep still until `BOARD CALIBRATED` (~6 seconds); calibration saves automatically. Then remove the board if needed.

For Isaac and RViz together, use [hardware bringup](../hardware_bringup/README.md).
