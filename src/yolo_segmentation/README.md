# YOLO cup and infuser masks

[YOLOE-26 Medium](https://docs.ultralytics.com/models/yoloe/) uses a reference box
for each object, then detects it in new frames.
The two cameras share one GPU model and keep separate reference profiles.
SAM stays available in `sam2_segmentation`.

## Install and build

```bash
cd ~/AssistWare
bash src/yolo_segmentation/scripts/install_yolo.sh
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select yolo_segmentation
```

Weights and Python dependencies live in `~/yolo_home`, outside the repository.

## Run

With Isaac running, in another terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
ros2 launch yolo_segmentation yolo.launch.py
```

Draw a tight box around the **cup**, then **infuser**, once in each view.
**Enter** confirms, **C** skips a class, **R** redraws, **Q** quits.
The model searches the whole image each frame and can detect objects again after
occlusion. Press **R** if a new reference is needed after a large viewpoint change.

Outputs: `/yolo/{camera,clair}/{tea_cup,tea_infuser}/mask`.
Each is a full-size `mono8` image: 0 background, 255 object. Source timestamps and
frame IDs are preserved. An undetected or skipped object produces an empty mask.
For F2G, use `ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=yolo`
instead of the standalone launch. It starts YOLO and supplies F2G's exact RGB
captures, so each mask stays aligned with its captured depth and camera pose.
In this combined launch, **Q** or closing the YOLO preview hides it while masks
continue publishing. **Ctrl+C** in the launch terminal stops the full pipeline.

Optional settings are in `config/yolo.yaml`. Saved boxes use cup XYWH, then infuser
XYWH. Use `params_file:=/absolute/path/yolo.yaml` and `display:=false` for headless
operation. `camera_reference` / `clair_reference` can supply reference image paths;
otherwise boxes refer to the first live frame. Rate limit: 15 FPS per camera.
Run YOLO and SAM separately for performance comparisons.

Default: Medium, 640-pixel inference, FP16. Measured about 14–15 mask FPS per camera
with Isaac and previews running on the RTX 5060 Ti. Large viewpoint changes can
still need new reference boxes; this is not a guarantee of continuous detection.
