"""Exercise managed previews with the real node and CPU-only ROS/model doubles."""

from contextlib import ExitStack
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
OBJECTS = ("tea_cup", "tea_infuser")
TOPICS = {"camera": "/fr3_camera/color/image_raw",
          "clair": "/fr3_clair/camera/color/image_raw"}


def expected_masks(pixels):
    masks = np.zeros((2, *pixels.shape[:2]), dtype=bool)
    masks[0, 10:25, 5:25] = True
    masks[1, 30:50, 40:50] = True
    return masks


class PreviewLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = self.stack.enter_context(TemporaryDirectory())
        checkpoint = Path(directory) / "model.pt"
        checkpoint.touch()
        self.overrides = {"model": str(checkpoint)}
        overrides = self.overrides

        class Node:
            def __init__(self, name):
                self.name, self.parameters = name, {}
                self.callbacks, self.outputs = {}, {}
                self.logger = SimpleNamespace(info=Mock())

            def declare_parameter(self, name, default):
                self.parameters[name] = overrides.get(name, default)

            def get_parameter(self, name):
                return SimpleNamespace(value=self.parameters[name])

            def get_logger(self):
                return self.logger

            def create_subscription(self, _type, topic, callback, _qos):
                self.callbacks[topic] = callback
                return callback

            def create_publisher(self, _type, topic, _qos):
                messages = self.outputs.setdefault(topic, [])
                return SimpleNamespace(publish=messages.append)

            def create_timer(self, interval, callback):
                return SimpleNamespace(interval=interval, callback=callback)

        class Bridge:
            def imgmsg_to_cv2(self, message, *, desired_encoding):
                if desired_encoding != "bgr8":
                    raise AssertionError("YOLO must receive BGR pixels.")
                return message.pixels.copy()

            def cv2_to_imgmsg(self, pixels, *, encoding):
                return SimpleNamespace(pixels=pixels.copy(), encoding=encoding, header=None)

        class Segmenter:
            def __init__(self, *_args):
                self.profiles = {}
                self.initialize = Mock(side_effect=self.initialize_profile)
                self.predict = Mock(side_effect=lambda _camera, pixels: expected_masks(pixels))
                self.reset = Mock(side_effect=self.profiles.clear)

            def initialize_profile(self, camera, _reference, boxes):
                self.profiles[camera] = boxes

        self.shutdown = Mock()
        modules = {
            "rclpy": SimpleNamespace(shutdown=self.shutdown),
            "rclpy.node": SimpleNamespace(Node=Node),
            "rclpy.executors": SimpleNamespace(
                ExternalShutdownException=type("Shutdown", (Exception,), {})),
            "rclpy.qos": SimpleNamespace(QoSProfile=lambda **kw: kw,
                                         ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1)),
            "sensor_msgs": SimpleNamespace(), "sensor_msgs.msg": SimpleNamespace(Image=object),
            "cv_bridge": SimpleNamespace(CvBridge=Bridge),
            "yolo_model": SimpleNamespace(OBJECTS=OBJECTS, YoloMasks=Segmenter),
        }
        self.stack.enter_context(patch.dict("sys.modules", modules))
        self.wait_key = self.stack.enter_context(patch.object(cv2, "waitKey", return_value=-1))
        self.imshow = self.stack.enter_context(patch.object(cv2, "imshow"))
        self.window_property = self.stack.enter_context(
            patch.object(cv2, "getWindowProperty", return_value=1))
        self.destroy_window = self.stack.enter_context(patch.object(cv2, "destroyWindow"))
        self.select_roi = self.stack.enter_context(patch.object(
            cv2, "selectROI", side_effect=[(5, 10, 20, 15), (40, 30, 10, 20)] * 2))
        spec = importlib.util.spec_from_file_location(
            "yolo_preview_test_node", PACKAGE / "scripts/yolo_masks.py")
        self.node_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.node_module)

    def message(self, camera, sequence=0):
        height, width = (80, 100) if camera == "camera" else (61, 93)
        return SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=sequence),
                                   frame_id=f"f2g_{camera}_optical_session_0"),
            pixels=np.full((height, width, 3), [240, 50, 10], np.uint8))

    def process(self, node, camera, sequence=0):
        message = self.message(camera, sequence)
        node.callbacks[TOPICS[camera]](message)
        node.timer.callback()
        return message

    def assert_published(self, node, camera, message, count):
        for index, name in enumerate(OBJECTS):
            outputs = node.outputs[f"/yolo/{camera}/{name}/mask"]
            self.assertEqual(len(outputs), count)
            self.assertIs(outputs[-1].header, message.header)
            self.assertEqual(outputs[-1].encoding, "mono8")
            np.testing.assert_array_equal(
                outputs[-1].pixels, expected_masks(message.pixels)[index].astype(np.uint8) * 255)

    def managed_node_with_preview(self):
        self.overrides["keep_running_on_close"] = True
        node = self.node_module.YoloNode()
        # HighGUI must never be queried for a window that has not been created.
        node.timer.callback()
        self.window_property.assert_not_called()
        message = self.process(node, "camera")
        self.assert_published(node, "camera", message, 1)
        self.assertEqual(node._preview_windows, {"YOLO camera"})
        self.assertEqual(self.imshow.call_count, 1)
        return node

    def test_standalone_q_shuts_down_before_selection_or_prediction(self):
        node = self.node_module.YoloNode()
        self.assertFalse(node.get_parameter("keep_running_on_close").value)
        self.wait_key.return_value = ord("q")
        self.process(node, "camera")
        self.shutdown.assert_called_once_with()
        self.select_roi.assert_not_called()
        node.segmenter.predict.assert_not_called()
        self.assertTrue(all(not messages for messages in node.outputs.values()))

    def test_managed_q_publishes_and_hidden_next_camera_can_select_boxes(self):
        node = self.managed_node_with_preview()
        self.wait_key.return_value = ord("Q")
        message = self.process(node, "camera", 1)
        self.assert_published(node, "camera", message, 2)
        self.shutdown.assert_not_called()
        self.assertTrue(node.display)
        self.assertFalse(node.preview_visible)
        self.assertEqual(node._preview_windows, set())
        self.destroy_window.assert_any_call("YOLO camera")
        self.assertEqual(self.imshow.call_count, 1)
        self.assertEqual(self.select_roi.call_count, 2)
        node.logger.info.assert_any_call(
            "Preview hidden; masks continue. Ctrl+C in launch stops segmentation.")

        # A second camera still needs its first prompts after the preview is hidden.
        self.wait_key.return_value = -1
        message = self.process(node, "clair", 2)
        self.assert_published(node, "clair", message, 1)
        self.assertEqual(self.select_roi.call_count, 4)
        self.assertEqual(self.select_roi.call_args.args[0], "YOLO clair")
        self.destroy_window.assert_any_call("YOLO clair")
        self.assertEqual(node._preview_windows, set())
        self.assertTrue(node.display)
        self.assertFalse(node.preview_visible)
        self.assertEqual(self.imshow.call_count, 1)
        self.assertEqual(node.segmenter.predict.call_count, 3)
        self.shutdown.assert_not_called()

    def assert_managed_window_close(self, *, raises):
        node = self.managed_node_with_preview()
        if raises:
            self.window_property.side_effect = cv2.error("window already destroyed")
            self.destroy_window.side_effect = cv2.error("window already destroyed")
        else:
            self.window_property.return_value = 0
        message = self.process(node, "camera", 1)
        self.assert_published(node, "camera", message, 2)
        self.window_property.assert_called_once_with("YOLO camera", cv2.WND_PROP_VISIBLE)
        self.assertTrue(node.display)
        self.assertFalse(node.preview_visible)
        self.assertEqual(node._preview_windows, set())
        self.assertEqual(self.imshow.call_count, 1)
        self.assertEqual(self.select_roi.call_count, 2)
        self.shutdown.assert_not_called()
        # Further frames must neither inspect destroyed windows nor recreate them.
        message = self.process(node, "camera", 2)
        self.assert_published(node, "camera", message, 3)
        self.assertEqual(self.window_property.call_count, 1)
        self.assertEqual(self.imshow.call_count, 1)
        self.shutdown.assert_not_called()

    def test_managed_window_close_keeps_publishing(self):
        self.assert_managed_window_close(raises=False)

    def test_managed_already_destroyed_window_keeps_publishing(self):
        self.assert_managed_window_close(raises=True)


if __name__ == "__main__":
    unittest.main()
