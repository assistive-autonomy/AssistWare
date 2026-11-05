# Clair wrist camera

Start Isaac and its saved camera graphs with
`ros2 launch fr3_isaac fr3.launch.py`. Wait for `FR3 READY`.

```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
ros2 launch clair_camera clair_camera.launch.py
```

RViz shows Clair RGB, depth, a 1-pixel point cloud and TFs in `world`. Closing RViz stops the filter. The F2G `/World/Camera` is unchanged.
