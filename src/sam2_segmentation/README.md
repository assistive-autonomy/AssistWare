# SAM 2.1 Small masks

Cup and infuser masks from both RGB cameras. Dependencies and weights live in
`~/sam2_home`; set `SAM2_ROOT` to use another installation.

## Install and build

```bash
cd ~/AssistWare
bash src/sam2_segmentation/scripts/install_sam2.sh
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select fr3_isaac sam2_segmentation
```

## Run

Terminal 1:

```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
ros2 launch fr3_isaac fr3.launch.py
```

Terminal 2, once Isaac is ready:

```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
ros2 launch sam2_segmentation sam2.launch.py
```

Draw a box around the **cup**, then the **infuser**, in each camera view.
**Enter** accepts, **C** skips an object, **R** redraws boxes, **Q** quits.
Compilation is disabled by default so masks start promptly after box selection.
SAM's video predictor remembers each object and follows it across frames as the
camera or object moves. Each camera has separate memory; both share one model.
Use **R** to reinitialize if tracking is lost after occlusion or leaving view.

Outputs: `/sam2/{camera,clair}/{tea_cup,tea_infuser}/mask`.
Each is a `mono8` image (0 background, 255 object), with the source size and header.
For F2G, use `ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=sam`
instead of the standalone launch. It starts SAM and supplies F2G's exact RGB
captures, keeping returned masks aligned with depth and camera pose.
In this combined launch, **Q** or closing the SAM preview hides it while masks
continue publishing. **Ctrl+C** in the launch terminal stops the full pipeline.

For saved boxes, edit `config/sam2.yaml`: two `[x,y,width,height]` boxes per camera,
cup first. Pass `params_file:=/absolute/path/sam2.yaml` for another config, or
`display:=false` to run with saved boxes and no windows. Rate limit: 15 Hz per camera;
actual speed depends on GPU load. Only the current RGB frame and a bounded recent
tracking history are kept. No video is recorded.
Headless mode needs fresh saved boxes after a simulation restart or image-size change.
Set `log_performance: true` for timing logs. Optional `compile_model: true` can
improve steady-state speed, but cold compilation can block the window and masks
for several minutes after drawing boxes.
