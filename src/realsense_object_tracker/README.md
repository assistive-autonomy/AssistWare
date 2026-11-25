# RealSense direct point-cloud tracker

Start camera, saved calibration, manual tracking and Isaac:
```bash
ros2 launch hardware_bringup hardware.launch.py direct_ptc_tracker:=true
```
Edit `config/objects.yaml` to add/remove names, then restart. One box prompt per name, in order; Enter accepts, C skips. `R` redraws; `Q` hides the preview. No model files are needed.

```yaml
objects: [tea_cup, tea_infuser, apple]
```

Outputs: `/object_tracker/<name>/{pose,points,status}`. RViz adds each object automatically. XYZ is the visible-surface centre; orientation is not estimated. Use `objects_file:=/path/objects.yaml` for a separate list.
