"""Send captured F2G estimates and masked RGB-D point sums to localisation."""

import json
import math

import numpy as np


OBJECTS = ("tea_cup", "tea_infuser")


def _matrix(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Prediction transforms must be finite 4x4 matrices.")
    return value.tolist()


def _capture_header(camera_name, frame):
    camera = camera_name.lower()
    if camera not in ("camera", "clair"):
        raise ValueError("Prediction camera must be Camera or Clair.")
    sim_time = float(frame["sim_time_s"])
    if not math.isfinite(sim_time) or sim_time < 0:
        raise ValueError("Prediction capture time must be finite and nonnegative.")

    sec, nanosec = divmod(round(sim_time * 1_000_000_000), 1_000_000_000)
    return {
        "camera": camera,
        "stamp": {"sec": sec, "nanosec": nanosec},
        "T_world_optical": _matrix(frame["T_world_optical"]),
    }


def prediction_payload(camera_name, frame, result):
    """Keep predictions and their original camera transform together, without RGB."""
    payload = _capture_header(camera_name, frame)
    objects = result.get("objects", {result.get("target_path"): result})
    payload["objects"] = {
        path.rsplit("/", 1)[-1]: {"T_cam_obj": _matrix(prediction["T_cam_obj"])}
        for path, prediction in objects.items()
        if path and path.rsplit("/", 1)[-1] in OBJECTS
    }
    return payload


def pointcloud_payload(camera_name, frame, masks):
    """Sum visible masked points in optical coordinates without building a cloud."""
    payload = _capture_header(camera_name, frame)
    intrinsics = np.asarray(frame["K"], dtype=np.float64)
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
            or not np.allclose(intrinsics[2], [0, 0, 1], atol=1e-8, rtol=0)):
        raise ValueError("RGB-D intrinsics must be a finite pinhole 3x3 matrix.")
    try:
        inverse = np.linalg.inv(intrinsics)
    except np.linalg.LinAlgError as error:
        raise ValueError("RGB-D intrinsics must be invertible.") from error
    depth = np.asarray(frame["depth"])
    if depth.ndim != 2 or depth.dtype.kind not in "fiu":
        raise ValueError("RGB-D depth must be a numeric 2D array of Z metres.")
    valid_depth = np.isfinite(depth) & (depth > 0) & (depth <= 1000)
    objects = {}
    for name in OBJECTS:
        mask = masks.get("/World/" + name)
        if mask is None:
            continue
        mask = np.asarray(mask)
        if mask.shape != depth.shape:
            raise ValueError("RGB-D mask and aligned depth must have the same shape.")
        rows, columns = np.nonzero((mask > 0) & valid_depth)
        count = len(rows)
        if count >= 50:
            z = depth[rows, columns].astype(np.float64)
            sums = inverse @ [np.dot(columns, z), np.dot(rows, z), z.sum(dtype=np.float64)]
            objects[name] = {"sum_xyz_cam": sums.tolist(), "point_count": count}
    payload["objects"] = objects
    return payload


class RosPredictionPublisher:
    """Own two small reliable JSON publishers and their private ROS context."""

    def __init__(self, camera_name):
        import rclpy
        from rclpy.context import Context
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String

        self.camera_name = camera_name.lower()
        if self.camera_name not in ("camera", "clair"):
            raise ValueError("Prediction camera must be Camera or Clair.")
        self._context = Context()
        rclpy.init(context=self._context, signal_handler_options=SignalHandlerOptions.NO)
        self._node = rclpy.create_node(f"f2g_{self.camera_name}_predictions",
                                       context=self._context, use_global_arguments=False)
        self._publisher = self._node.create_publisher(
            String, "/f2g/predictions",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self._pointcloud_publisher = self._node.create_publisher(
            String, "/rgbd_ptc/observations",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self._String = String
        self._closed = False

    def publish(self, frame, result):
        if self._closed:
            raise RuntimeError("The F2G prediction publisher is closed.")
        payload = prediction_payload(self.camera_name, frame, result)
        self._publisher.publish(self._String(data=json.dumps(payload, allow_nan=False)))

    def publish_pointcloud(self, frame, masks):
        if self._closed:
            raise RuntimeError("The F2G prediction publisher is closed.")
        payload = pointcloud_payload(self.camera_name, frame, masks)
        self._pointcloud_publisher.publish(self._String(data=json.dumps(payload, allow_nan=False)))

    def close(self):
        if not self._closed:
            self._closed = True
            self._node.destroy_node()
            self._context.try_shutdown()
