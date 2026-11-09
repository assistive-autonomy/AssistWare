# F2G-Pose

Build once:
```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select clair_camera f2g
```

Server in a separate terminal; wait for `READY`:
```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

In a ROS terminal:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true
```

Optional: `segmenter:=yolo` or `segmenter:=sam`; draw cup/infuser boxes in both views.
Saved boxes: `segmenter_params_file:=/absolute/config.yaml segmenter_display:=false`.
Ctrl+C stops Isaac/segmentation; stop the server separately.
