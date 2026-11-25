# Second account on twinforge

Log in to the destination account (currently `care_eng`) and run:

```bash
bash /srv/assistware/setup.sh
source ~/.config/AssistWare/env.sh
ros2 launch hardware_bringup hardware.launch.py --show-args
```

Setup creates `~/AssistWare` from the local Git snapshot and LFS assets, builds the ROS packages, and extracts Isaac Sim into `~/isaacsim` if needed. Allow about 30 GB of free space. SAM2, YOLO and F2G use the shared runtimes and weights in `/srv/assistware`. The saved RealSense calibration seeds the account's own configuration on first setup. Isaac may fetch NVIDIA scene assets on first launch.

Source `~/.config/AssistWare/env.sh` in every ROS and F2G terminal. To update the checkout later, use `git pull --ff-only` with your own GitHub access and rerun setup.

For the real FR3, use your own SSH key. If you do not already have one, run `ssh-keygen -t ed25519`. Then authorize it on the NUC from your own terminal:

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub robot@192.168.106.24
ssh -o BatchMode=yes robot@192.168.106.24 hostname
```

For hardware bringup without the robot connection, use `ros2 launch hardware_bringup hardware.launch.py robot_state:=false`. For MATLAB, use your account's licensed installation with ROS Toolbox.

**Prompt for the other agent**

> On twinforge as care_eng, run bash /srv/assistware/setup.sh, then source ~/.config/AssistWare/env.sh. Verify the private workspace, the saved RealSense extrinsics, shared model imports and ROS launch discovery. Report any missing account permissions. Leave robot motion disabled.
