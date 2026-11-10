#!/usr/bin/env bash
# Enable FCI in Desk first. Keep this terminal open; Ctrl+C stops bringup.
exec ssh -tt -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o ConnectTimeout=5 robot@192.168.106.24 "
  if docker top cooked_deploy -eo args | grep -q '^/opt/ros/humble/lib/controller_manager/ros2_control_node'; then
    echo 'CookED arm bringup is already running; keep its existing terminal open.'
    exit 1
  fi
  exec docker exec -it cooked_deploy bash -lc '
    source /opt/ros/humble/setup.bash &&
    exec ros2 launch \
      --launch-prefix /usr/bin/true \
      --launch-prefix-filter \"^crisp_py_franka_hand_adapter[.]py$\" \
      cooked_runtime franka_bringup.launch.py robot_name:=clare
  '
"
