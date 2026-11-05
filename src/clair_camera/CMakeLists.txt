cmake_minimum_required(VERSION 3.16)
project(clair_camera)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)

add_executable(pointcloud_range_filter
  src/pointcloud_range_filter.cpp
  src/pointcloud_range_filter_utils.cpp)
target_compile_features(pointcloud_range_filter PRIVATE cxx_std_17)
target_include_directories(pointcloud_range_filter PRIVATE include)
ament_target_dependencies(pointcloud_range_filter rclcpp rcl_interfaces sensor_msgs)

install(TARGETS pointcloud_range_filter DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz DESTINATION share/${PROJECT_NAME})
ament_package()
