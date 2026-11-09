# YOLO masks

Install/build once; dependencies stay in `~/yolo_home`:
```bash
cd ~/AssistWare
bash src/yolo_segmentation/scripts/install_yolo.sh
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select yolo_segmentation
```

With Isaac running, in another ROS terminal:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch yolo_segmentation yolo.launch.py
```

Draw cup, then infuser boxes in both views. Enter accepts; C skips; R redraws; Q quits.
For F2G, use this instead of the standalone launches:
```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=yolo
```

Headless: save fresh XYWH boxes in `config/yolo.yaml`, then pass `display:=false`.
Alternative config: `params_file:=/absolute/path/yolo.yaml`. Ctrl+C stops the launch.
