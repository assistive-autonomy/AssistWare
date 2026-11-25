# RealSense extrinsic calibration

Stop hardware bringup. Place the board at its registered position and keep it and the camera still:
```bash
ros2 launch realsense_Extrinsics_calibraion calibration.launch.py
```
Wait for `BOARD CALIBRATED`, check the cloud in RViz, then Ctrl+C. Saved automatically to `~/.config/AssistWare/realsense_extrinsics.json`.

Normal tracking uses that saved result; no board required:
```bash
ros2 launch hardware_bringup hardware.launch.py
```

Registered large-marker corners, island X/Y (mm): **A, marker 0: (506, 956)**; **B, marker 30: (1166, 956)**. Printed surface **5 mm above tabletop**. Exclude the small margin squares; preserve the board's orientation.
