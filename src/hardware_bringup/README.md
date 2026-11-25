# Hardware bringup

Build once:
```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to hardware_bringup
```

Robot connection: enable FCI in Desk; keep this terminal open.
```bash
bash ~/AssistWare/src/hardware_bringup/scripts/start_robot.sh
```

Normal launch: camera, saved calibration and robot mirror; no object tracking.
```bash
source ~/AssistWare/install/setup.bash
ros2 launch hardware_bringup hardware.launch.py
```

Isaac follows the real arm and fingers using CookED's `/clare/joint_states` over SSH. Keep FCI and the NUC bringup running; mirroring itself sends no robot commands. Local feedback: `/hardware_bringup/robot_joint_states`. Use `robot_state:=false` for an offline scene.

Without feedback: Isaac keeps the saved scene pose at startup, or the last mirrored pose afterward. Mirroring resumes when fresh feedback returns.

Robot control: stop the previous bringup/control bridge, then choose one:
```bash
ros2 launch hardware_bringup hardware.launch.py control_type:=joint
ros2 launch hardware_bringup hardware.launch.py control_type:=velocity
```
These default to dry run. Add `execute:=true` for physical commands. Normal bringup uses `control_type:=none`. Joint input: `/fr3_hardware/joint_trajectory` (`JointTrajectory`); velocity input: `/fr3_hardware/twist` (`TwistStamped`, fresh stamp, frame `base`, 30 Hz). See `src/fr3_control/README.md` for limits.

Objects for all real-camera modes: edit `src/realsense_object_tracker/config/objects.yaml`, then restart. One box per name, in list order; Enter accepts, C skips. `R` redraws; `Q` hides the preview.
```yaml
objects: [tea_cup, tea_infuser, apple]
```
RViz and Isaac displays adapt automatically. New objects use position markers in direct mode and 6D boxes with F2G; the existing cup/infuser meshes retain their measured fits. Optional: `objects_file:=/path/objects.yaml`.

Direct point-cloud positions (no model/server):
```bash
ros2 launch hardware_bringup hardware.launch.py direct_ptc_tracker:=true
```

F2G 6D poses: start the server in another terminal, then choose SAM or YOLO:
```bash
bash ~/AssistWare/src/F2G/start_server.sh
```
```bash
ros2 launch hardware_bringup hardware.launch.py f2g:=true segmenter:=sam
ros2 launch hardware_bringup hardware.launch.py f2g:=true segmenter:=yolo
```
F2G processes large object lists in batches of up to three; more objects reduce update rate.

Optional stable boxes: run `ros2 launch localisation localisation.launch.py type:=real` in another terminal. Stopping localisation restores raw F2G boxes automatically.

After moving the camera: stop bringup, place the board at its registered position and orientation, then run:
```bash
ros2 launch realsense_Extrinsics_calibraion calibration.launch.py
```
Wait for `BOARD CALIBRATED`, check RViz, then Ctrl+C. Normal hardware bringup uses the saved result; no board is needed.
