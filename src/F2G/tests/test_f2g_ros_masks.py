"""Capture/mask isolation without Isaac, plus an optional real DDS loopback."""

import copy
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


spec = importlib.util.spec_from_file_location(
    "f2g_ros_masks", Path(__file__).resolve().parents[1] / "f2g_ros_masks.py")
masks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(masks)
CUP, INFUSER = masks.OBJECT_PATHS


class Image:
    def __init__(self):
        self.header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0), frame_id="")


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.messages, self.callbacks, self.work = {}, {}, []
        self.context = Mock()
        self.node = Mock()

        def publisher(_image, topic, _qos):
            self.messages[topic] = []
            return SimpleNamespace(publish=self.messages[topic].append)

        def subscription(_image, topic, callback, _qos):
            self.callbacks[topic] = callback
            return callback

        def spin_once(**_kwargs):
            if self.work:
                self.work.pop(0)()

        self.node.create_publisher.side_effect = publisher
        self.node.create_subscription.side_effect = subscription
        self.executor = Mock()
        self.executor.spin_once.side_effect = spin_once
        self.rclpy = SimpleNamespace(init=Mock(), create_node=Mock(return_value=self.node))
        modules = {
            "rclpy": self.rclpy,
            "rclpy.context": SimpleNamespace(Context=Mock(return_value=self.context)),
            "rclpy.executors": SimpleNamespace(
                SingleThreadedExecutor=Mock(return_value=self.executor)),
            "rclpy.qos": SimpleNamespace(QoSProfile=lambda **kwargs: kwargs,
                                         ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1)),
            "rclpy.signals": SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0)),
            "sensor_msgs": SimpleNamespace(),
            "sensor_msgs.msg": SimpleNamespace(Image=Image),
        }
        patcher = patch.dict("sys.modules", modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.bridge = masks.RosMaskBridge("yolo")
        self.addCleanup(self.bridge.close)

    def frame(self, sequence=1):
        return dict(rgb=np.arange(36, dtype=np.uint8).reshape(3, 4, 3),
                    depth=np.full((3, 4), sequence, np.float32), K=np.eye(3),
                    T_world_optical=np.eye(4), frame_id=sequence, sim_time_s=0.0)

    def submit(self, camera="camera", sequence=1):
        frame = self.frame(sequence)
        self.bridge.submit(camera, frame)
        return frame, self.messages[f"/f2g/{camera}/image_raw"][-1]

    def respond(self, image, path, camera="camera", pixels=None, **changes):
        response = Image()
        response.header = copy.deepcopy(image.header)
        response.height, response.width = 3, 4
        response.encoding, response.step = "mono8", 6
        if pixels is None:
            pixels = np.full((3, 4), 255, np.uint8)
        rows = np.full((3, 6), 42, dtype=np.uint8)  # Padding is not mask data.
        rows[:, :4] = pixels
        response.data = rows.tobytes()
        response.__dict__.update(changes)
        topic = f"/yolo/{camera}/{path.rsplit('/', 1)[1]}/mask"
        self.work.append(lambda: self.callbacks[topic](response))
        return response

    def test_exact_rgb_and_owned_depth_camera_metadata(self):
        original, image = self.submit()
        self.assertEqual((image.encoding, image.height, image.width, image.step),
                         ("rgb8", 3, 4, 12))
        self.assertEqual(image.data, original["rgb"].tobytes())
        self.respond(image, CUP)
        self.respond(image, INFUSER)
        original["rgb"][:] = 0
        original["depth"][:] = 0
        original["K"][:] = 0
        frame, result = self.bridge.poll("camera", (CUP, INFUSER))
        np.testing.assert_array_equal(frame["rgb"], self.frame()["rgb"])
        np.testing.assert_array_equal(frame["depth"], self.frame()["depth"])
        np.testing.assert_array_equal(frame["K"], np.eye(3))
        self.assertEqual(frame["mask_rgb_header"], {
            "stamp": {"sec": image.header.stamp.sec, "nanosec": image.header.stamp.nanosec},
            "frame_id": image.header.frame_id})
        self.assertEqual(set(result), {CUP, INFUSER})
        for mask in result.values():
            self.assertEqual(mask.dtype, np.uint8)
            self.assertTrue(mask.flags.c_contiguous)
            np.testing.assert_array_equal(mask, np.ones((3, 4), np.uint8))
        self.assertIsNone(self.bridge.poll("camera", (CUP, INFUSER)))

    def test_empty_is_a_response_but_missing_other_object_waits(self):
        _, image = self.submit()
        self.respond(image, CUP, pixels=np.zeros((3, 4), np.uint8))
        self.assertIsNone(self.bridge.poll("camera", (CUP, INFUSER)))
        self.respond(image, INFUSER)
        _, result = self.bridge.poll("camera", (CUP, INFUSER))
        self.assertFalse(result[CUP].any())
        self.assertTrue(result[INFUSER].all())

    def test_different_frames_and_cameras_cannot_complete_each_other(self):
        _, old = self.submit(sequence=1)
        _, new = self.submit(sequence=2)
        _, clair = self.submit("clair", sequence=3)
        self.respond(old, CUP)
        self.respond(new, INFUSER)
        self.respond(clair, CUP, camera="clair")
        self.respond(new, CUP, camera="clair")  # Same topic camera, wrong header.
        self.assertIsNone(self.bridge.poll("camera", (CUP, INFUSER)))
        self.assertIsNone(self.bridge.poll("clair", (CUP, INFUSER)))
        self.respond(new, CUP)
        frame, _ = self.bridge.poll("camera", (CUP, INFUSER))
        self.assertEqual(frame["frame_id"], 2)
        self.respond(old, INFUSER)
        self.assertIsNone(self.bridge.poll("camera", (CUP, INFUSER)))

    def test_newest_complete_frame_wins(self):
        for sequence in (1, 2, 3):
            _, image = self.submit(sequence=sequence)
            self.respond(image, CUP)
            self.respond(image, INFUSER)
        frame, _ = self.bridge.poll("camera", (CUP, INFUSER))
        self.assertEqual(frame["frame_id"], 3)
        self.assertIsNone(self.bridge.poll("camera", (CUP, INFUSER)))

    def test_wrong_shapes_encodings_values_and_truncation_are_ignored(self):
        _, image = self.submit()
        for change in (dict(width=5), dict(height=4), dict(encoding="rgb8"),
                       dict(step=3), dict(data=b"short"), dict(data=b"\x03" * 18)):
            self.respond(image, CUP, **change)
            self.assertIsNone(self.bridge.poll("camera", CUP))
        self.respond(image, CUP, pixels=np.ones((3, 4), np.uint8))
        self.assertIsNotNone(self.bridge.poll("camera", CUP))

    def test_cache_is_bounded_stale_captures_expire_and_clear_invalidates(self):
        self.bridge._cache_size = 2
        with patch.object(masks.time, "monotonic", return_value=10.0):
            for sequence in range(3):
                _, image = self.submit(sequence=sequence)
            self.assertEqual(len(self.bridge._pending["camera"]), 2)
        with patch.object(masks.time, "monotonic", return_value=14.0):
            self.respond(image, CUP)
            self.assertIsNone(self.bridge.poll("camera", CUP))
            self.assertFalse(self.bridge._pending["camera"])
        _, image = self.submit()
        self.respond(image, CUP)
        self.bridge.clear()
        self.assertIsNone(self.bridge.poll("camera", CUP))

    def test_repeated_sim_time_and_clear_cannot_reuse_header(self):
        _, first = self.submit()
        _, duplicate = self.submit()
        self.assertNotEqual(masks._header_key(first.header), masks._header_key(duplicate.header))
        self.bridge.clear()
        _, second = self.submit()
        self.assertNotEqual(masks._header_key(first.header), masks._header_key(second.header))

    def test_timestamp_tracks_simulation_reset_for_sam(self):
        frame = self.frame()
        frame["sim_time_s"] = 12.25
        self.bridge.submit("camera", frame)
        before = self.messages["/f2g/camera/image_raw"][-1]
        self.assertEqual(masks._header_key(before.header)[:2], (12, 250_000_000))
        self.bridge.clear()
        frame["sim_time_s"] = 0.0
        self.bridge.submit("camera", frame)
        after = self.messages["/f2g/camera/image_raw"][-1]
        self.assertLess(masks._header_key(after.header)[:2], masks._header_key(before.header)[:2])
        self.respond(before, CUP)
        self.assertIsNone(self.bridge.poll("camera", CUP))

    def test_lifecycle_owns_context_without_signal_handlers(self):
        self.rclpy.init.assert_called_once_with(context=self.context, signal_handler_options=0)
        self.bridge.close()
        self.bridge.close()
        self.context.try_shutdown.assert_called_once_with()
        self.node.destroy_node.assert_called_once_with()
        self.executor.shutdown.assert_called_once_with(timeout_sec=0.0)
        self.assertIsNone(self.bridge.poll("camera", CUP))
        with self.assertRaises(RuntimeError):
            self.submit()

    def test_invalid_segmenter_and_unsupported_object_fail_explicitly(self):
        with self.assertRaises(ValueError):
            masks.RosMaskBridge("isaac")
        with self.assertRaises(ValueError):
            self.bridge.poll("camera", ("/World/blue_ceramic_plate",))

    def test_mask_producer_disconnection_is_reported_for_requested_camera(self):
        self.node.count_publishers.side_effect = lambda topic: int(topic == '/yolo/camera/tea_cup/mask')
        self.assertTrue(self.bridge.publishers_present('camera', (CUP,)))
        self.assertFalse(self.bridge.publishers_present('camera', (CUP, INFUSER)))
        self.assertFalse(self.bridge.publishers_present('clair', (CUP,)))


@unittest.skipUnless(os.environ.get("F2G_TEST_ROS") == "1", "Set F2G_TEST_ROS=1 with ROS sourced.")
class RosLoopbackTests(unittest.TestCase):
    def test_actual_ros_image_round_trip(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image as RosImage
        import time

        bridge = masks.RosMaskBridge("yolo")
        self.addCleanup(bridge.close)
        context = Context()
        rclpy.init(context=context, signal_handler_options=SignalHandlerOptions.NO)
        self.addCleanup(context.try_shutdown)
        node = rclpy.create_node("f2g_mask_loopback_test", context=context)
        self.addCleanup(node.destroy_node)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        self.addCleanup(executor.shutdown)
        qos = QoSProfile(depth=4, reliability=ReliabilityPolicy.BEST_EFFORT)
        publishers = [node.create_publisher(
            RosImage, f"/yolo/camera/{path.rsplit('/', 1)[1]}/mask", qos)
            for path in masks.OBJECT_PATHS]

        def segment(image):
            self.assertEqual(image.encoding, "rgb8")
            for publisher in publishers:
                response = RosImage()
                response.header = image.header
                response.height, response.width = image.height, image.width
                response.encoding, response.step = "mono8", image.width + 1
                padded = np.full((image.height, response.step), 19, np.uint8)
                padded[:, :image.width] = 255
                response.data = padded.tobytes()
                publisher.publish(response)

        node.create_subscription(RosImage, "/f2g/camera/image_raw", segment, qos)
        deadline = time.monotonic() + 8.0
        while (bridge._publishers["camera"].get_subscription_count() == 0
               or any(publisher.get_subscription_count() == 0 for publisher in publishers)):
            self.assertLess(time.monotonic(), deadline, "ROS discovery timed out.")
            executor.spin_once(timeout_sec=0.01)
            bridge.poll("camera", (CUP, INFUSER))
        bridge.submit("camera", dict(rgb=np.zeros((3, 4, 3), np.uint8), frame_id=37,
                                     depth=np.ones((3, 4), np.float32), K=np.eye(3),
                                     sim_time_s=12.25))
        result = None
        while result is None and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.01)
            result = bridge.poll("camera", (CUP, INFUSER))
        self.assertIsNotNone(result, "ROS mask round trip timed out.")
        frame, received = result
        self.assertEqual(frame["frame_id"], 37)
        for mask in received.values():
            np.testing.assert_array_equal(mask, np.ones((3, 4), np.uint8))


if __name__ == "__main__":
    unittest.main()
