cmake_minimum_required(VERSION 3.8)
project(fr3_control)
find_package(ament_cmake REQUIRED)
install(PROGRAMS scripts/control_bridge.py scripts/twist_bridge.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/remote_control.py scripts/remote_twist_control.py scripts/cartesian_velocity.py
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
ament_package()
