cmake_minimum_required(VERSION 3.8)
project(localisation)

find_package(ament_cmake REQUIRED)
install(PROGRAMS scripts/localisation_node.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/pose_stabiliser.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
ament_package()
