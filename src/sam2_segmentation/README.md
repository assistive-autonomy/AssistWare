# SAM masks

Install/build once; dependencies stay in `~/sam2_home`:
```bash
cd ~/AssistWare
bash src/sam2_segmentation/scripts/install_sam2.sh
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select fr3_isaac sam2_segmentation
```

With Isaac running, in another ROS terminal:
```bash
source ~/AssistWare/install/setup.bash
ros2 launch sam2_segmentation sam2.launch.py
```

Draw cup, then infuser boxes in both views. Enter accepts; C skips; R redraws; Q quits.
For F2G, use this instead of the standalone launches:
```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=sam
```

Headless: save fresh XYWH boxes in `config/sam2.yaml`, then pass `display:=false`.
Alternative config: `params_file:=/absolute/path/sam2.yaml`. Ctrl+C stops the launch.
