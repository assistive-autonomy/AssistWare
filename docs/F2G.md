# F2G integration

F2G estimates an object's **6D pose**: its 3D position and orientation. We use
either the fixed **Camera** or the **Clair RealSense camera** on the robot wrist.

## How it works

```mermaid
flowchart TD
    A[Camera or Clair in Isaac Sim] --> B[F2G client inside Isaac]
    B -->|Image, depth, object mask, camera calibration| C[F2G server on the same PC]
    C -->|Estimated position, orientation and size| B
    B --> D[F2G window: boxes, axes and world poses]
```

The **server** is a separate Python process that keeps the F2G model loaded
and runs it on the GPU. It listens at `http://127.0.0.1:8765`. Its Python
environment and model weights stay outside the repo, under `~/f2g_pose_home`
or `~/f2g_pose_work`.

The **client** captures colour images and matching depth from Isaac. Isaac
also supplies an object mask: the pixels belonging to each target. The client
sends these inputs to the server, receives the estimated pose in camera
coordinates, then uses the camera's pose to express it in world coordinates.
The server never receives the object's true simulator pose.

## Main parts

| Part | Job |
|---|---|
| `src/F2G/start_server.sh` | Starts the separate model server. |
| `src/F2G/f2g_pose_server.py` | Receives images and runs pose estimation. |
| `src/F2G/isaac_f2g_live.py` | Captures camera data and displays results. |
| `src/F2G/run_fr3_f2g.py` | Starts the client after FR3 startup and closes it on exit. |
| `src/clair_camera/` | Filters Clair point clouds and provides the RViz view. |

Clair's saved scene graphs publish camera images, depth, point clouds and
coordinate transforms to ROS. F2G uses its own Isaac capture and local HTTP
connection; RViz is optional.

## Run

**Terminal 1 — server:**

```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

Wait for **READY** and leave it running.

**Terminal 2 — simulation and client:**

```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true
```

In the F2G window, select **Camera** or **Clair**. **All three** estimates the
cup, infuser and blue plate together. Results are displayed in Isaac; the
client does not move the robot or publish estimated poses to ROS.

Omit `f2g:=true` for the normal FR3 launch. The flag starts only the client;
the server stays in its own terminal.
