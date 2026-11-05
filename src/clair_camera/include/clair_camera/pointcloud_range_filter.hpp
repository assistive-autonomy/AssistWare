#ifndef CLAIR_CAMERA__POINTCLOUD_RANGE_FILTER_HPP_
#define CLAIR_CAMERA__POINTCLOUD_RANGE_FILTER_HPP_

#include <cstdint>
#include <string>

#include "sensor_msgs/msg/point_cloud2.hpp"

namespace clair_camera
{

// Range is measured from the origin of input.header.frame_id. Input and output
// must be distinct messages. On failure, error describes the unsupported layout.
// Sample every point_stride-th input point before range filtering (not voxelization).
bool filter_pointcloud_range(
  const sensor_msgs::msg::PointCloud2 & input,
  double max_range_m,
  sensor_msgs::msg::PointCloud2 & output,
  std::string & error,
  std::int64_t point_stride = 1);

}  // namespace clair_camera

#endif  // CLAIR_CAMERA__POINTCLOUD_RANGE_FILTER_HPP_
