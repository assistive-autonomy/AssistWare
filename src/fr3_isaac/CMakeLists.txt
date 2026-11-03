cmake_minimum_required(VERSION 3.8)
project(fr3_isaac)

find_package(ament_cmake REQUIRED)

install(PROGRAMS scripts/fr3_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME fr3_node
)
install(DIRECTORY launch config sim
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.pyc" EXCLUDE
)

ament_package()
