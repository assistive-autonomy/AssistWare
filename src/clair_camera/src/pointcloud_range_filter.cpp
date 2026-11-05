#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "clair_camera/pointcloud_range_filter.hpp"
#include "rcl_interfaces/msg/parameter_descriptor.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

namespace clair_camera
{

class PointCloudRangeFilter final : public rclcpp::Node
{
public:
  PointCloudRangeFilter()
  : Node("pointcloud_range_filter"), warning_clock_(RCL_STEADY_TIME)
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = true;
    descriptor.description = "Incoming cloud in the camera's optical frame";
    const auto input_topic = declare_parameter<std::string>("input_topic", "/points_raw", descriptor);
    descriptor.description = "Cloud with finite points within max_range_m";
    const auto output_topic = declare_parameter<std::string>("output_topic", "/points", descriptor);
    descriptor.description = "Maximum Euclidean distance from the input frame origin, in metres";
    max_range_m_ = declare_parameter<double>("max_range_m", 1.2, descriptor);
    if (!std::isfinite(max_range_m_) || max_range_m_ <= 0.0) {
      throw std::invalid_argument("max_range_m must be finite and greater than zero");
    }
    if (input_topic.empty() || output_topic.empty() || input_topic == output_topic) {
      throw std::invalid_argument("input_topic and output_topic must be nonempty and different");
    }
    descriptor.read_only = false;
    descriptor.description = "Keep every Nth input point before range filtering; 1 keeps all points";
    point_stride_ = declare_parameter<std::int64_t>("point_stride", 4, descriptor);
    if (point_stride_ < 1) {
      throw std::invalid_argument("point_stride must be an integer greater than or equal to one");
    }
    parameter_callback_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & parameters) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        auto stride = point_stride_;
        for (const auto & parameter : parameters) {
          if (parameter.get_name() == "point_stride") {
            if (parameter.get_type() != rclcpp::ParameterType::PARAMETER_INTEGER ||
              parameter.as_int() < 1)
            {
              result.successful = false;
              result.reason = "point_stride must be an integer greater than or equal to one";
              return result;
            }
            stride = parameter.as_int();
          }
        }
        point_stride_ = stride;
        return result;
      });

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
      output_topic, qos);
    subscription_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      input_topic, qos,
      [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr input) {
        auto output = std::make_unique<sensor_msgs::msg::PointCloud2>();
        std::string error;
        if (!filter_pointcloud_range(*input, max_range_m_, *output, error, point_stride_)) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), warning_clock_, 5000,
            "Dropping unsupported point cloud: %s", error.c_str());
          return;
        }
        if (!received_valid_cloud_) {
          RCLCPP_INFO(
            get_logger(), "First cloud in '%s': retained %u of %llu points within %.3f m (stride %lld)",
            input->header.frame_id.c_str(), output->width,
            static_cast<unsigned long long>(input->width) * input->height, max_range_m_,
            static_cast<long long>(point_stride_));
          if (output->width == 0) {
            RCLCPP_WARN(get_logger(), "First cloud has no finite points inside the range limit");
          }
          received_valid_cloud_ = true;
        }
        publisher_->publish(std::move(output));
      });
    RCLCPP_INFO(
      get_logger(), "Filtering %s -> %s with a %.3f m range limit and point stride %lld",
      input_topic.c_str(), output_topic.c_str(), max_range_m_,
      static_cast<long long>(point_stride_));
  }

private:
  double max_range_m_;
  std::int64_t point_stride_;
  bool received_valid_cloud_{false};
  rclcpp::Clock warning_clock_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr parameter_callback_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr subscription_;
};

}  // namespace clair_camera

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<clair_camera::PointCloudRangeFilter>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("pointcloud_range_filter"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
