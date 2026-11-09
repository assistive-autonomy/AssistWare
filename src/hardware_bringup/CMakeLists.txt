cmake_minimum_required(VERSION 3.8)
project(hardware_bringup)

find_package(ament_cmake REQUIRED)
install(PROGRAMS scripts/static_scene.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/scene_tracking.py scripts/position_fit.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
ament_package()
