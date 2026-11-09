# F2G-Pose in AssistWare

FR3 bringup runs Camera and Clair together. Each publishes its raw estimate
and matching render-time camera transform on `/f2g/predictions`. Run
`ros2 launch localisation localisation.launch.py echo:=true` in terminal 3 to
publish world-frame poses and compare them with Isaac. See
[localisation](../localisation/README.md).

Matched masks and Z-depth also produce compact point-cloud sums on
`/rgbd_ptc/observations`. Localisation publishes their world XYZ centroids on
`/rgbd_ptc_calir/object_poses` and `/rgbd_ptc_camera/object_poses`, without an
F2G prediction or an orientation estimate.

The integration is in `~/AssistWare/src/F2G`. Dependencies, models, weights and
CUDA extensions stay in the existing `~/f2g_pose_work` installation, or
`~/f2g_pose_home` when the work installation is absent. `F2G_ROOT` can select
another installation.

Build the added packages once in a ROS terminal:

```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select clair_camera f2g
source install/setup.bash
```

**1. Start the external F2G server in its own terminal:**

```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

Wait for **READY** and keep the terminal open. If a server is already running,
check `curl -s http://127.0.0.1:8765/health` and reuse it when `ready` and
`batch_supported` are both `true`. Only one worker can use port 8765. This
project server supports three-object batches; the installer's older
`start_f2g_server.sh` may only support a single object.

**2. Launch Isaac Sim with the F2G client:**

```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true
```

The normal `ros2 launch fr3_isaac fr3.launch.py` keeps F2G disabled. The F2G flag
starts the Isaac capture/display client and uses the server from step 1; it
does not start another server.
The server may start later. Camera capture, box selection and mask publication
run independently; pose estimation connects automatically when the server is ready.

Choose masks with `segmenter:=isaac` (default), `segmenter:=sam`, or
`segmenter:=yolo`, for example:

```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=yolo
```

SAM/YOLO start automatically only with this F2G selection. Draw tight cup and
infuser boxes once in each camera view; both streams then remain active.
External segmenters estimate **cup + infuser** only, with no Isaac mask fallback.
They segment F2G's RGB captures and return masks with matching headers; the client
reuses each capture's exact depth, calibration and render-time camera pose.
Ctrl+C stops Isaac and its selected segmenter together. The server stays separate.
Closing the segmenter preview or pressing Q hides the preview without stopping
its mask stream. Keep the combined launch and F2G server terminals running.
For saved boxes/headless segmentation, pass `segmenter_params_file:=/path/config.yaml`
and `segmenter_display:=false` (see the selected package's README).

For an already running simulation, open Window → Script Editor and run:

```python
import runpy; runpy.run_path("/home/farhad/AssistWare/src/F2G/isaac_f2g_live.py", run_name="__main__")
```

With Isaac masks, the window opens in **All three** mode: cup, infuser and blue plate together.
Each camera has its own F2G window. Use its object dropdown for one object.
Save sample writes captures under `src/F2G/outputs`. Pausing or closing a
camera's F2G window pauses that stream; its localisation poses expire to NaN.

The client uses the selected masks, RGB, aligned metre Z-depth and camera
intrinsics. The model estimates object pose; it does not receive simulator
object poses. Its sensor/semantic edits are temporary and it makes no robot
commands. See [LIVE_ISAAC.txt](LIVE_ISAAC.txt) for controls and coordinate
conventions.

The copied source includes offline payload, batching and capture tests:

```bash
bash -c 'source ~/AssistWare/src/F2G/activate_f2g.sh; python -m unittest discover -s ~/AssistWare/src/F2G/tests'
```

Historical logs, saved outputs and backups were not copied from the source
workspace. The external model installation remains unchanged.
