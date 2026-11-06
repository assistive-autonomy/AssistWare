"""Exercise the ROS node's startup and first prompts without ROS, CUDA, or GUI windows."""

from contextlib import ExitStack, nullcontext
import importlib.util
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml


PACKAGE = Path(__file__).resolve().parents[1]


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = self.stack.enter_context(TemporaryDirectory())
        checkpoint = Path(directory) / "sam2.1_hiera_small.pt"
        checkpoint.touch()
        self.overrides = {"checkpoint": str(checkpoint)}
        self.events, self.streams = [], []
        overrides, events, streams = self.overrides, self.events, self.streams
        self.pixels = np.full((80, 100, 3), [240, 50, 10], np.uint8)
        masks = np.zeros((2, 80, 100), dtype=bool)
        masks[0, 10:25, 5:25] = True
        masks[1, 30:50, 40:50] = True
        self.expected_masks = masks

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
                if desired_encoding != "rgb8":
                    raise AssertionError("SAM must receive RGB pixels.")
                return message.pixels.copy()

            def cv2_to_imgmsg(self, pixels, *, encoding):
                return SimpleNamespace(pixels=pixels.copy(), encoding=encoding, header=None)

        class Stream:
            def __init__(self, predictor):
                self.predictor = predictor
                self.process = Mock(side_effect=self.infer)
                self.reset = Mock()
                streams.append(self)

            def infer(self, _rgb, _boxes):
                events.append("inference")
                return masks.copy()

        self.predictor = SimpleNamespace(memory_attention=SimpleNamespace(forward=Mock()))
        self.builder = Mock(return_value=self.predictor)
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True), set_num_threads=Mock(),
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))),
            bfloat16="bfloat16", autocast=lambda *_a, **_kw: nullcontext())
        self.shutdown = Mock()
        modules = {
            "rclpy": SimpleNamespace(shutdown=self.shutdown),
            "rclpy.node": SimpleNamespace(Node=Node),
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=type("Shutdown", (Exception,), {})),
            "rclpy.qos": SimpleNamespace(QoSProfile=lambda **kw: kw,
                                         ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1)),
            "sensor_msgs": SimpleNamespace(), "sensor_msgs.msg": SimpleNamespace(Image=object),
            "cv_bridge": SimpleNamespace(CvBridge=Bridge), "torch": torch,
            "sam2": SimpleNamespace(),
            "sam2.build_sam": SimpleNamespace(build_sam2_video_predictor=self.builder),
            "sam2_video_stream": SimpleNamespace(Sam2VideoStream=Stream),
        }
        self.stack.enter_context(patch.dict("sys.modules", modules))
        self.wait_key = self.stack.enter_context(patch.object(cv2, "waitKey", return_value=-1))
        self.imshow = self.stack.enter_context(patch.object(cv2, "imshow"))
        self.window_property = self.stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
        self.destroy_window = self.stack.enter_context(patch.object(cv2, "destroyWindow"))
        boxes = itertools.cycle(((5, 10, 20, 15), (40, 30, 10, 20)))

        def select(*_args):
            events.append("box")
            return next(boxes)

        self.select_roi = self.stack.enter_context(patch.object(cv2, "selectROI", side_effect=select))
        spec = importlib.util.spec_from_file_location("sam2_startup_node", PACKAGE / "scripts/sam2_masks.py")
        self.node_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.node_module)

    def test_default_startup_selects_boxes_then_publishes_first_masks_without_compilation(self):
        node = self.node_module.Sam2Masks()
        self.assertIs(self.builder.call_args.kwargs["vos_optimized"], False)
        self.assertEqual(len(self.streams), 2)
        self.assertTrue(all(stream.predictor is self.predictor for stream in self.streams))
        self.assertTrue(all(stream.process.call_count == 0 for stream in self.streams))
        self.select_roi.assert_not_called()
        header = SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=345),
                                 frame_id="f2g_camera_optical_session_0")
        message = SimpleNamespace(header=header, pixels=self.pixels)
        node.callbacks["/fr3_camera/color/image_raw"](message)
        node.timer.callback()
        self.assertEqual(self.events, ["box", "box", "inference"])
        rgb, boxes = self.streams[0].process.call_args.args
        np.testing.assert_array_equal(rgb, self.pixels)
        np.testing.assert_array_equal(boxes, [[5, 10, 25, 25], [40, 30, 50, 50]])
        for index, name in enumerate(("tea_cup", "tea_infuser")):
            outputs = node.outputs[f"/sam2/camera/{name}/mask"]
            self.assertEqual(len(outputs), 1)
            self.assertIs(outputs[0].header, header)
            self.assertEqual(outputs[0].encoding, "mono8")
            np.testing.assert_array_equal(outputs[0].pixels, self.expected_masks[index].astype(np.uint8)*255)
            self.assertFalse(node.outputs[f"/sam2/clair/{name}/mask"])
        # A subsequent frame reuses the prompts and video state without another dialog.
        node.callbacks["/fr3_camera/color/image_raw"](message)
        node.timer.callback()
        self.assertEqual(self.events, ["box", "box", "inference", "inference"])
        self.assertFalse(any("compil" in call.args[0].lower() for call in node.logger.info.call_args_list))

    def test_installed_yaml_default_also_uses_eager_model(self):
        parameters = yaml.safe_load((PACKAGE / "config/sam2.yaml").read_text())["sam2_masks"]["ros__parameters"]
        self.overrides.update(parameters)
        self.node_module.Sam2Masks()
        self.assertIs(self.builder.call_args.kwargs["vos_optimized"], False)
        self.assertTrue(all(stream.process.call_count == 0 for stream in self.streams))

    def test_compiled_model_remains_explicitly_available(self):
        self.overrides["compile_model"] = True
        self.node_module.Sam2Masks()
        self.assertIs(self.builder.call_args.kwargs["vos_optimized"], True)

    def send_frame(self, node, camera="camera", seconds=12):
        header = SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=0),
                                 frame_id="f2g_"+camera+"_optical_session_0")
        topic = "/fr3_camera/color/image_raw" if camera == "camera" else "/fr3_clair/camera/color/image_raw"
        node.callbacks[topic](SimpleNamespace(header=header, pixels=self.pixels))
        node.timer.callback()
        return header

    def assert_hidden_publishing(self, node, header, count=2):
        self.assertFalse(node.preview_visible)
        self.assertTrue(node.display, "Hiding a preview must preserve interactive prompting.")
        self.shutdown.assert_not_called()
        self.assertFalse(node._preview_windows)
        self.assertEqual(self.imshow.call_count, 1)
        for name in ("tea_cup", "tea_infuser"):
            messages = node.outputs[f"/sam2/camera/{name}/mask"]
            self.assertEqual(len(messages), count)
            self.assertIs(messages[-1].header, header)

    def test_managed_q_hides_preview_but_keeps_masks_and_new_camera_prompts(self):
        self.overrides["keep_running_on_close"] = True
        node = self.node_module.Sam2Masks()
        self.send_frame(node)
        self.window_property.assert_not_called()  # No query before the first imshow.
        self.wait_key.return_value = ord("q")
        header = self.send_frame(node, seconds=13)
        self.assert_hidden_publishing(node, header)
        self.destroy_window.assert_called_once_with("SAM2 camera")
        self.wait_key.return_value = -1
        clair_header = self.send_frame(node, "clair", seconds=14)
        self.assertEqual(self.select_roi.call_count, 4)
        self.destroy_window.assert_called_with("SAM2 clair")
        self.assertEqual(self.imshow.call_count, 1)
        for name in ("tea_cup", "tea_infuser"):
            self.assertIs(node.outputs[f"/sam2/clair/{name}/mask"][-1].header, clair_header)

    def assert_closed_window_continues(self, *, raises=False):
        self.overrides["keep_running_on_close"] = True
        node = self.node_module.Sam2Masks()
        self.send_frame(node)
        if raises:
            self.window_property.side_effect = cv2.error("Window no longer exists")
            self.destroy_window.side_effect = cv2.error("Window no longer exists")
        else:
            self.window_property.return_value = 0
        header = self.send_frame(node, seconds=13)
        self.assert_hidden_publishing(node, header)
        self.window_property.assert_called_once_with("SAM2 camera", cv2.WND_PROP_VISIBLE)
        header = self.send_frame(node, seconds=14)
        self.assert_hidden_publishing(node, header, count=3)
        self.assertEqual(self.window_property.call_count, 1)

    def test_managed_window_close_keeps_mask_publication_running(self):
        self.assert_closed_window_continues()

    def test_managed_destroyed_window_error_keeps_mask_publication_running(self):
        self.assert_closed_window_continues(raises=True)

    def test_standalone_q_still_shuts_down_before_processing_another_frame(self):
        node = self.node_module.Sam2Masks()
        self.assertFalse(node.keep_running_on_close)
        self.send_frame(node)
        self.wait_key.return_value = ord("q")
        self.send_frame(node, seconds=13)
        self.shutdown.assert_called_once_with()
        self.assertEqual(self.streams[0].process.call_count, 1)
        self.assertEqual(len(node.outputs["/sam2/camera/tea_cup/mask"]), 1)

    def test_hidden_preview_still_allows_interactive_reselection_after_simulation_reset(self):
        self.overrides["keep_running_on_close"] = True
        node = self.node_module.Sam2Masks()
        self.send_frame(node)
        self.wait_key.return_value = ord("q")
        node.timer.callback()  # Hide while no frame is pending.
        self.wait_key.return_value = -1
        header = self.send_frame(node, seconds=1)
        self.assert_hidden_publishing(node, header)
        self.streams[0].reset.assert_called_once_with()
        self.assertEqual(self.select_roi.call_count, 4)
        self.destroy_window.assert_called_with("SAM2 camera")


if __name__ == "__main__":
    unittest.main()
