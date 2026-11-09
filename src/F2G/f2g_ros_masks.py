"""Match external segmentation masks to the exact RGB/depth capture sent to F2G."""

from collections import OrderedDict
from functools import partial
import math
import time
import uuid

import numpy as np


CAMERAS = ("camera", "clair")
OBJECT_PATHS = ("/World/tea_cup", "/World/tea_infuser")


def _header_key(header):
    return (int(header.stamp.sec), int(header.stamp.nanosec), header.frame_id)


def _decode_mask(message, shape):
    """Honor Image row padding; reject resized or nonbinary segmentation results."""
    height, width = shape
    if (message.encoding != "mono8" or message.height != height
            or message.width != width or message.step < width):
        return None
    try:
        pixels = np.frombuffer(bytes(message.data), dtype=np.uint8)
        if pixels.size != height * message.step:
            return None
        pixels = pixels.reshape(height, message.step)[:, :width]
        if not np.all((pixels == 0) | (pixels == 1) | (pixels == 255)):
            return None
        return np.ascontiguousarray(pixels != 0, dtype=np.uint8)
    except (TypeError, ValueError, OverflowError):
        return None


class RosMaskBridge:
    """Own a ROS context and bounded capture cache; spin only when polled."""

    def __init__(self, segmenter, cache_size=24, max_age_s=3.0, node_name="f2g_mask_bridge"):
        if segmenter not in ("sam", "yolo"):
            raise ValueError("External segmenter must be sam or yolo.")
        if cache_size < 1 or max_age_s <= 0:
            raise ValueError("Capture cache size and lifetime must be positive.")
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image

        self._context = Context()
        rclpy.init(context=self._context, signal_handler_options=SignalHandlerOptions.NO)
        self._node = rclpy.create_node(node_name, context=self._context,
                                       use_global_arguments=False)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._image_type = Image
        self._cache_size, self._max_age_s = int(cache_size), float(max_age_s)
        self._pending = {camera: OrderedDict() for camera in CAMERAS}
        self._session = uuid.uuid4().hex[:12]
        self._generation = 0
        self._last_stamps = {}
        self._closed = False
        qos = QoSProfile(depth=4, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._publishers = {
            camera: self._node.create_publisher(Image, f"/f2g/{camera}/image_raw", qos)
            for camera in CAMERAS
        }
        prefix = "sam2" if segmenter == "sam" else "yolo"
        self._mask_prefix = prefix
        self._subscriptions = [
            self._node.create_subscription(
                Image, f"/{prefix}/{camera}/{path.rsplit('/', 1)[1]}/mask",
                partial(self._receive, camera, path), qos)
            for camera in CAMERAS for path in OBJECT_PATHS
        ]

    def _expire(self, camera):
        pending = self._pending[camera]
        cutoff = time.monotonic() - self._max_age_s
        while pending and next(iter(pending.values()))["created"] < cutoff:
            pending.popitem(last=False)

    def submit(self, camera, frame):
        """Publish RGB once and retain its immutable camera/depth metadata."""
        if self._closed:
            raise RuntimeError("The external mask bridge is closed.")
        rgb = frame["rgb"]
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("External segmentation requires an HxWx3 uint8 RGB image.")
        sim_time = float(frame["sim_time_s"])
        if not math.isfinite(sim_time) or sim_time < 0:
            raise ValueError("Capture simulation time must be finite and nonnegative.")
        snapshot = {key: value.copy() if isinstance(value, np.ndarray) else value
                    for key, value in frame.items()}
        message = self._image_type()
        stamp_ns = round(sim_time * 1_000_000_000)
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(
            stamp_ns, 1_000_000_000)
        previous, duplicates = self._last_stamps.get(camera, (None, 0))
        duplicates = duplicates + 1 if previous == stamp_ns else 0
        self._last_stamps[camera] = (stamp_ns, duplicates)
        message.header.frame_id = f"f2g_{camera}_optical_{self._session}_{self._generation}"
        if duplicates:
            message.header.frame_id += f"_duplicate_{duplicates}"
        message.height, message.width = rgb.shape[:2]
        message.encoding, message.is_bigendian = "rgb8", 0
        message.step = message.width * 3
        message.data = snapshot["rgb"].tobytes()
        key = _header_key(message.header)
        snapshot["mask_rgb_header"] = {
            "stamp": {"sec": key[0], "nanosec": key[1]}, "frame_id": key[2]}
        self._expire(camera)
        pending = self._pending[camera]
        pending[key] = {"frame": snapshot, "masks": {}, "created": time.monotonic()}
        while len(pending) > self._cache_size:
            pending.popitem(last=False)
        self._publishers[camera].publish(message)

    def _receive(self, camera, path, message):
        self._expire(camera)
        entry = self._pending[camera].get(_header_key(message.header))
        if entry is not None:
            mask = _decode_mask(message, entry["frame"]["rgb"].shape[:2])
            if mask is not None:
                entry["masks"].setdefault(path, mask)

    def poll(self, camera, paths):
        """Return the newest complete (capture, masks), with no cross-frame fallback."""
        if self._closed:
            return None
        paths = (paths,) if isinstance(paths, str) else tuple(paths)
        if not paths or any(path not in OBJECT_PATHS for path in paths):
            raise ValueError("SAM and YOLO support only tea_cup and tea_infuser.")
        for _ in range(16):
            self._executor.spin_once(timeout_sec=0.0)
        self._expire(camera)
        pending = self._pending[camera]
        for key, entry in reversed(pending.items()):
            if all(path in entry["masks"] for path in paths):
                for older_key in tuple(pending):
                    del pending[older_key]
                    if older_key == key:
                        break
                return entry["frame"], {path: entry["masks"][path] for path in paths}
        return None

    def publishers_present(self, camera, paths):
        """Whether every requested mask topic currently has a live producer."""
        return all(self._node.count_publishers(
            f"/{self._mask_prefix}/{camera}/{path.rsplit('/', 1)[1]}/mask") > 0
                   for path in paths)

    def clear(self):
        self._generation += 1
        self._last_stamps.clear()
        for pending in self._pending.values():
            pending.clear()

    def close(self):
        if not self._closed:
            self._closed = True
            self.clear()
            self._executor.shutdown(timeout_sec=0.0)
            self._node.destroy_node()
            self._context.try_shutdown()
