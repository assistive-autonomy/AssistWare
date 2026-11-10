# Hardware bringup

Build once:
```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to hardware_bringup
```

Normal launch: saved calibration, no board needed.
```bash
source ~/AssistWare/install/setup.bash
ros2 launch hardware_bringup hardware.launch.py
```

Real-camera SAM + F2G: start the server in another terminal, then launch:
```bash
bash ~/AssistWare/src/F2G/start_server.sh
```
```bash
ros2 launch hardware_bringup hardware.launch.py f2g:=true segmenter:=sam
```
Draw cup, then infuser boxes; Enter accepts. `R` redraws, `Q` hides the preview. Orange/cyan 6D boxes update in Isaac.

Optional stable boxes: run `ros2 launch localisation localisation.launch.py type:=real` in another terminal. Stopping localisation restores raw F2G boxes automatically.

After moving the camera: place the board at its **same registered position and orientation**. Keep both still.
```bash
ros2 launch hardware_bringup hardware.launch.py recalibrate:=true
```
Wait for `BOARD CALIBRATED` (~6 seconds). Calibration saves automatically; the board can then be removed.

Mark the board's outline before removing it. Ctrl+C stops everything.
