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

**Terminal 2 — run the ROS setup above, then launch:**

```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true
```

Use this launch instead of the normal bringup. Select **Camera** or **Clair**
in the F2G window.

## Clair camera view (optional)

In another ROS terminal, with Isaac running:

```bash
ros2 launch clair_camera clair_camera.launch.py
```

Ctrl+C stops each launch. [F2G overview](docs/F2G.md).
