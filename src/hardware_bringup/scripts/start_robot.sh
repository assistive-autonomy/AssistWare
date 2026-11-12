#!/usr/bin/env bash
# Enable FCI in Desk first. Keep this terminal open; Ctrl+C stops bringup.
exec ssh -tt -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o ConnectTimeout=5 robot@192.168.106.24 "
  robot_process_table=\$(docker top cooked_deploy -eo pid,args) || exit 1
  if printf '%s\n' \"\$robot_process_table\" | grep -Eq '^[[:space:]]*[0-9]+[[:space:]]+/opt/ros/humble/lib/controller_manager/ros2_control_node([[:space:]]|$)'; then
    echo 'CookED arm bringup is already running; keep its existing terminal open.'
    exit 1
  fi
  exec docker exec -it cooked_deploy bash -lc '
    source /opt/ros/humble/setup.bash &&
    exec env RMW_IMPLEMENTATION=rmw_fastrtps_cpp ros2 launch \
      --launch-prefix /usr/bin/true \
      --launch-prefix-filter \"^crisp_py_franka_hand_adapter[.]py$\" \
      cooked_runtime franka_bringup.launch.py robot_name:=clare
  '
"
