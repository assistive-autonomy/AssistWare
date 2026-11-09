# RealSense object tracker

Start the camera and saved world calibration first, then:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch realsense_object_tracker tracking.launch.py
```

Tracks cup + infuser and opens RViz. Optional: `target:=tea_cup`, `target:=tea_infuser`, or `rviz:=false`.

Models and Python environment remain in `~/ros2_ws`.
For camera, trackers, RViz and Isaac together, use [hardware bringup](../hardware_bringup/README.md).
