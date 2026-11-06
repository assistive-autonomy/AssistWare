cmake_minimum_required(VERSION 3.8)
project(sam2_segmentation)

find_package(ament_cmake REQUIRED)

install(PROGRAMS scripts/sam2_masks scripts/sam2_masks.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/sam2_video_stream.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/install_sam2.sh DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})

ament_package()
