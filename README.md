# AssistWare

## Build

```bash
sudo apt install git-lfs
git lfs install
cd ~/AssistWare
git lfs pull
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

## Set up each ROS terminal

```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
```

## FR3 bringup

```bash
ros2 launch fr3_isaac fr3.launch.py
```

Wait for `FR3 READY` and `SCENE OBJECTS READY`.

## Bringup with F2G

**Terminal 1 — server:**

```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

Wait for `READY` and leave it running.

The server can also be started later: segmentation works first, and F2G connects automatically.

**Terminal 2 — run the ROS setup above, then launch:**

```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true
```

Use this launch instead of the normal bringup. F2G runs both **Camera** and
**Clair**, with a preview for each.

Choose the F2G masks (default: `isaac`):

```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=yolo
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=sam
```

SAM/YOLO start with this launch. Draw cup and infuser boxes in each view.
Their F2G mode estimates these two objects only. Ctrl+C stops both processes.

**Terminal 3 — world poses and comparison:**

```bash
source ~/AssistWare/install/setup.bash
ros2 launch localisation localisation.launch.py echo:=true
```

Publishes `/f2g_camera/object_poses`, `/f2g_clair/object_poses`,
`/rgbd_ptc_calir/object_poses` and `/rgbd_ptc_camera/object_poses` in the same
order as `/fr3/object_names`. Each RGB-D topic uses its camera's masked
point-cloud centroid with `NaN` orientation. Other objects are `NaN`.
Omit `echo:=true` for quiet output. [Details](src/localisation/README.md).

## Clair camera view (optional)

In another ROS terminal, with Isaac running:

```bash
ros2 launch clair_camera clair_camera.launch.py
```

Ctrl+C stops each launch. [F2G overview](<docs/F2G 6d pose estimation/F2G.md>).

## SAM 2.1 masks (optional)

With Isaac running, in another ROS terminal:

```bash
ros2 launch sam2_segmentation sam2.launch.py
```

Draw a box around the cup, then the infuser, in each view.
[Install and details](src/sam2_segmentation/README.md).

## YOLO masks (optional)

With Isaac running, in another ROS terminal:

```bash
ros2 launch yolo_segmentation yolo.launch.py
```

Draw a box around the cup, then the infuser, in each view.
[Install and details](src/yolo_segmentation/README.md).
