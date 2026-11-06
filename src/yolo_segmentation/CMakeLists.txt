cmake_minimum_required(VERSION 3.8)
project(yolo_segmentation)

find_package(ament_cmake REQUIRED)

install(PROGRAMS scripts/yolo_masks scripts/yolo_masks.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/yolo_model.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/install_yolo.sh DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})

ament_package()
