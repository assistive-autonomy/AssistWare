cmake_minimum_required(VERSION 3.8)
project(hardware_bringup)

find_package(ament_cmake REQUIRED)
install(PROGRAMS scripts/static_scene.py scripts/realsense_f2g.py scripts/robot_state_relay.py scripts/start_robot.sh
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/scene_tracking.py scripts/position_fit.py scripts/f2g_visuals.py
  scripts/realsense_f2g_data.py scripts/stable_pose_override.py scripts/robot_joint_mirror.py
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
ament_package()
