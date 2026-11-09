cmake_minimum_required(VERSION 3.8)
project(f2g)

find_package(ament_cmake REQUIRED)

install(PROGRAMS
  activate_f2g.sh
  start_server.sh
  f2g_pose_server.py
  f2g_batch.py
  isaac_f2g_live.py
  launch_isaac_f2g.py
  run_fr3_f2g.py
  f2g_ros_masks.py
  f2g_ros_predictions.py
  DESTINATION share/${PROJECT_NAME}
)
install(FILES README.md LIVE_ISAAC.txt
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
