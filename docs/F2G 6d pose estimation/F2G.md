# F2G integration

F2G estimates an object's **6D pose**: its 3D position and orientation. We use
either the fixed **Camera** or the **Clair RealSense camera** on the robot wrist.

## How it works

```mermaid
flowchart TD
    A[Camera or Clair in Isaac Sim] --> B[F2G client inside Isaac]
    B -->|Exact RGB capture| S[Selected segmenter: Isaac / SAM / YOLO]
    S -->|Matching object masks| B
    B -->|Image, depth, object mask, camera calibration| C[F2G server on the same PC]
    C -->|Estimated position, orientation and size| B
    B --> D[F2G window: boxes, axes and world poses]
```

The **server** is a separate Python process that keeps the F2G model loaded
and runs it on the GPU. It listens at `http://127.0.0.1:8765`. Its Python
environment and model weights stay outside the repo, under `~/f2g_pose_home`
or `~/f2g_pose_work`.

The **client** captures colour images and matching depth from Isaac. The selected
segmenter supplies an object mask: the pixels belonging to each target. The client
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
SAM/YOLO receive the client's RGB over ROS and return masks tagged with the same
header. Each mask is paired with that exact capture's depth and camera pose.

## Run

**Terminal 1 — server:**

```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

Wait for **READY** and leave it running.
Starting the server after the simulation also works: box selection and masks
do not wait for it, and F2G connects automatically when it becomes ready.

**Terminal 2 — simulation and client:**

```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true
```

Add `segmenter:=yolo` or `segmenter:=sam` to start and use that segmenter.
`segmenter:=isaac` is the default. SAM/YOLO need cup and infuser boxes once per
view and estimate those two objects only; they never fall back to Isaac masks.
Ctrl+C also stops the selected segmenter.

In the F2G window, select **Camera** or **Clair**. With Isaac masks, **All three** estimates the
cup, infuser and blue plate together. Results are displayed in Isaac; the
client does not move the robot or publish estimated poses to ROS.

Omit `f2g:=true` for the normal FR3 launch. The flag starts only the client;
the server stays in its own terminal.
