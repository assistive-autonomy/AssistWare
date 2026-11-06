# F2G-Pose in AssistWare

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
infuser boxes in the active camera view; switch cameras to initialize its view.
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
Use the object dropdown for one object and the camera dropdown for **Camera**
or **Clair**. Save sample writes captures under `src/F2G/outputs`.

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
