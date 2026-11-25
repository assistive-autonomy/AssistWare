# AssistWare

On twinforge, set up a second Linux account from the shared checkout and model runtimes:
```bash
bash /srv/assistware/setup.sh
source ~/.config/AssistWare/env.sh
```
Source `env.sh` in each new terminal. [Account setup and robot SSH access](docs/shared-account.md).

Build once:
```bash
sudo apt install git-lfs
git lfs install
cd ~/AssistWare
git lfs pull
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

In each ROS terminal:
```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
```

Robot connection: enable FCI in Desk; keep this terminal open.
```bash
bash ~/AssistWare/src/hardware_bringup/scripts/start_robot.sh
```

Hardware in another terminal: saved calibration and robot mirror; no object tracking.
```bash
ros2 launch hardware_bringup hardware.launch.py
ros2 launch hardware_bringup hardware.launch.py robot_state:=false
```

Robot control: choose one hardware launch; stop the previous bringup/control bridge before switching:
```bash
ros2 launch hardware_bringup hardware.launch.py control_type:=joint execute:=true
ros2 launch hardware_bringup hardware.launch.py control_type:=velocity execute:=true
```
Omit `execute:=true` for dry-run validation/preview. Default `control_type:=none` keeps normal bringup read-only. Each joint target must be within **0.5 rad** of its measured position; this does not check obstacle clearance.

MATLAB: `q7` contains seven target joint angles in radians. Completion waits for stable measured error ≤0.01 rad.
```matlab
cd ~/AssistWare/src/matlab/matlab_IK_solver/hardware
run_fr3_fast(q7)          % Preserve gripper.
```
Use `run_fr3_fast(q7,'open')` or `run_fr3_fast(q7,'close')` to operate the gripper after the arm arrives.

Cartesian velocity topics and limits: `src/fr3_control/README.md`.

Real-camera objects: edit `src/realsense_object_tracker/config/objects.yaml`, then restart. The same ordered list drives direct tracking, SAM, YOLO and RViz/Isaac displays. One box per name; Enter accepts, C skips, R redraws.
```yaml
objects: [tea_cup, tea_infuser, apple]
```

Direct point-cloud tracking:
```bash
ros2 launch hardware_bringup hardware.launch.py direct_ptc_tracker:=true
```

After moving the camera, stop hardware bringup and place the board at its registered position/orientation. Wait for `BOARD CALIBRATED`, check RViz, then Ctrl+C before starting hardware bringup.
```bash
ros2 launch realsense_Extrinsics_calibraion calibration.launch.py
```

Simulation only; wait for `FR3 READY` and `SCENE OBJECTS READY`:
```bash
ros2 launch fr3_isaac fr3.launch.py
```

Target following (starts Isaac with Cartesian impedance and both cameras):
```bash
ros2 launch target_following target_following.launch.py
```
Use this instead of the normal simulation launch. Wait for `TARGET FOLLOWING READY`, select **World → target**, press **W**, and drag its arrows. No F2G server or localisation node is needed. [Details](src/target_following/README.md).

F2G server in a separate terminal; wait for `READY`:
```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

Real camera with manual box prompts and F2G 6D boxes (choose SAM or YOLO):
```bash
ros2 launch hardware_bringup hardware.launch.py f2g:=true segmenter:=sam
ros2 launch hardware_bringup hardware.launch.py f2g:=true segmenter:=yolo
```

Then launch simulation with F2G. Optional: `segmenter:=yolo` or `segmenter:=sam`; draw cup/infuser boxes in both views.
```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=sam
```

Localisation in another ROS terminal (required for simulation mesh/grasp placement):
```bash
ros2 launch localisation localisation.launch.py type:=sim echo:=true
```
For the real camera:
```bash
ros2 launch localisation localisation.launch.py type:=real echo:=true
```

Ctrl+C stops each launch. Package READMEs contain standalone camera/mask commands.
