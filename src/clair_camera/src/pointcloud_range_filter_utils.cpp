#include "clair_camera/pointcloud_range_filter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "sensor_msgs/msg/point_field.hpp"

namespace clair_camera
{
namespace
{

using PointField = sensor_msgs::msg::PointField;

bool host_is_big_endian()
{
  const std::uint16_t value = 1;
  std::uint8_t first_byte;
  std::memcpy(&first_byte, &value, sizeof(first_byte));
  return first_byte == 0;
}

template<typename Scalar>
double read_scalar(const std::uint8_t * data, bool swap_bytes)
{
  std::array<std::uint8_t, sizeof(Scalar)> bytes;
  std::memcpy(bytes.data(), data, bytes.size());
  if (swap_bytes) {
    std::reverse(bytes.begin(), bytes.end());
  }
  Scalar value;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return static_cast<double>(value);
}

double coordinate(const std::uint8_t * point, const PointField & field, bool swap_bytes)
{
  return field.datatype == PointField::FLOAT32 ?
         read_scalar<float>(point + field.offset, swap_bytes) :
         read_scalar<double>(point + field.offset, swap_bytes);
}

}  // namespace

bool filter_pointcloud_range(
  const sensor_msgs::msg::PointCloud2 & input,
  double max_range_m,
  sensor_msgs::msg::PointCloud2 & output,
  std::string & error,
  std::int64_t point_stride)
{
  error.clear();
  if (&input == &output) {
    error = "input and output messages must be distinct";
    return false;
  }
  if (!std::isfinite(max_range_m) || max_range_m <= 0.0) {
    error = "max_range_m must be finite and greater than zero";
    return false;
  }
  if (point_stride < 1) {
    error = "point_stride must be an integer greater than or equal to one";
    return false;
  }

  std::array<const PointField *, 3> xyz{};
  for (const auto & field : input.fields) {
    const std::size_t axis = field.name == "x" ? 0 :
      field.name == "y" ? 1 : field.name == "z" ? 2 : 3;
    if (axis == xyz.size()) {
      continue;
    }
    if (xyz[axis] != nullptr) {
      error = "duplicate coordinate field: " + field.name;
      return false;
    }
    const std::uint64_t size = field.datatype == PointField::FLOAT32 ? 4 :
      field.datatype == PointField::FLOAT64 ? 8 : 0;
    if (field.count != 1 || size == 0 ||
      static_cast<std::uint64_t>(field.offset) + size > input.point_step)
    {
      error = "coordinate field " + field.name +
        " must be one FLOAT32 or FLOAT64 within point_step";
      return false;
    }
    xyz[axis] = &field;
  }
  if (std::any_of(xyz.begin(), xyz.end(), [](const auto * field) {return field == nullptr;})) {
    error = "point cloud must contain x, y and z fields";
    return false;
  }

  const std::uint64_t row_bytes = static_cast<std::uint64_t>(input.width) * input.point_step;
  const std::uint64_t input_bytes = static_cast<std::uint64_t>(input.height) * input.row_step;
  const std::uint64_t point_count = static_cast<std::uint64_t>(input.width) * input.height;
  // A flattened PointCloud2 has uint32 width and row_step, including for an
  // all-retained result. Reject impossible output dimensions before allocating.
  if (input.point_step == 0 || row_bytes > input.row_step ||
    input_bytes > input.data.size() ||
    point_count > std::numeric_limits<std::uint32_t>::max() ||
    point_count * input.point_step > std::numeric_limits<std::uint32_t>::max())
  {
    error = "invalid dimensions, row_step, point_step or truncated point data";
    return false;
  }

  output.header = input.header;
  output.fields = input.fields;
  output.is_bigendian = input.is_bigendian;
  output.point_step = input.point_step;
  output.height = 1;
  output.width = 0;
  output.is_dense = true;
  const auto stride = static_cast<std::uint64_t>(point_stride);
  const auto sampled_count = point_count == 0 ? 0 : 1 + (point_count - 1) / stride;
  output.data.resize(static_cast<std::size_t>(sampled_count * input.point_step));

  const bool swap_bytes = input.is_bigendian != host_is_big_endian();
  std::size_t retained_bytes = 0;
  for (std::uint64_t index = 0; index < point_count; index += stride) {
    const auto * point = input.data.data() +
      static_cast<std::size_t>(index / input.width) * input.row_step +
      static_cast<std::size_t>(index % input.width) * input.point_step;
    const double x = coordinate(point, *xyz[0], swap_bytes);
    const double y = coordinate(point, *xyz[1], swap_bytes);
    const double z = coordinate(point, *xyz[2], swap_bytes);
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
      std::hypot(x, y, z) <= max_range_m)
    {
      std::memcpy(output.data.data() + retained_bytes, point, input.point_step);
      retained_bytes += input.point_step;
      ++output.width;
    }
  }
  output.data.resize(retained_bytes);
  output.row_step = static_cast<std::uint32_t>(retained_bytes);
  return true;
}

}  // namespace clair_camera
