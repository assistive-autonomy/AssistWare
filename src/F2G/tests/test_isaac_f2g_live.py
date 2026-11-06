"""Capture ownership and per-object isolation; no live Isaac/server required."""

from collections import deque
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


source = Path(__file__).resolve().parents[1] / "isaac_f2g_live.py"
spec = importlib.util.spec_from_file_location("isaac_f2g_live", source)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

try:
    from pxr import Sdf, Usd
except ImportError:
    Sdf = Usd = None


class Targets:
    def __init__(self, targets):
        self.items = list(targets)

    def RemoveItemEdits(self, target):
        self.items = [item for item in self.items if item != target]


class PerObjectTests(unittest.TestCase):
    def make_frame(self, target="/World/tea_infuser"):
        shape = (12, 16)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[2:10, 5:12] = 1
        return {
            "rgb": np.full((*shape, 3), 90, dtype=np.uint8),
            "depth": np.full(shape, .8, dtype=np.float32),
            "mask": mask,
            "K": np.array([[16, 0, 8], [0, 16, 6], [0, 0, 1]], dtype=np.float32),
            "frame_id": 37,
            "target_path": target,
            "T_world_optical": np.eye(4),
            "renderer_frame_id": None,
            "sim_time_s": 12.5,
            "sample_time_utc": "2026-10-28T14:00:00+00:00",
            "valid_pixels": int(mask.sum()),
        }

    def test_mask_includes_only_exact_object_and_its_subtree(self):
        ids = np.array([[0, 1, 2, 3], [4, 5, 6, 2]], dtype=np.uint32)
        labels = {
            "0": "BACKGROUND",
            "1": "/World/tea_cup",
            "2": "/World/tea_cup/Body",
            "3": "/World/tea_cup/Handle/Mesh",
            "4": "/World/tea_cup_extra",
            "5": "/World/tea_cup_extra/Mesh",
            "6": "/World/tea_infuser/Mesh",
        }
        mask, matched = live.target_mask(ids, {"idToLabels": labels}, "/World/tea_cup")
        np.testing.assert_array_equal(mask, [[0, 1, 1, 1], [0, 0, 0, 1]])
        self.assertEqual(set(matched), {1, 2, 3})
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(mask.flags.c_contiguous)

    def test_missing_target_does_not_fall_back_to_another_object(self):
        info = {"idToLabels": {"1": "/World/tea_cup"}}
        with self.assertRaisesRegex(live.FrameNotReady, "/World/tea_infuser"):
            live.target_mask(np.ones((2, 2), dtype=np.uint32), info, "/World/tea_infuser")

    def test_blank_native_path_uses_only_exact_unique_class_token(self):
        target = "/World/blue_ceramic_plate"
        token = live.object_semantic_label(target)
        ids = np.array([[0, 4, 5, 6], [7, 8, 9, 4]], dtype=np.uint32)
        info = {
            "idToLabels": {str(i): "" for i in (0, 4, 5, 6, 7, 8, 9)},
            "idToSemantics": {
                "4": {"class": "plate, " + token},
                "5": {"class": token + "_extra"},
                "6": {"class": "f2g_target"},
                "7": {"class": "f2g_world_tea_infuser", "instance": token},
                "8": {"class": "prefix_" + token},
                "9": {"class": token + ", ceramic"},
            },
        }
        mask, matched = live.target_mask(ids, info, target)
        np.testing.assert_array_equal(mask, [[0, 1, 0, 0], [0, 0, 1, 1]])
        self.assertEqual(set(matched), {4, 9})

    def test_shared_generic_semantics_do_not_merge_unrelated_objects(self):
        info = {
            "idToLabels": {"1": "", "2": ""},
            "idToSemantics": {
                "1": {"class": "f2g_target, f2g_world_tea_cup"},
                "2": {"class": "f2g_target, f2g_world_tea_infuser"},
            },
        }
        with self.assertRaisesRegex(live.FrameNotReady, "/World/blue_ceramic_plate"):
            live.target_mask(np.array([[1, 2]], dtype=np.uint32), info,
                             "/World/blue_ceramic_plate")

    def test_prediction_uses_captured_target_and_only_its_mask(self):
        frame = self.make_frame()
        transform = np.eye(4)
        transform[:3, 3] = [.1, -.05, .8]

        def respond(url, *, body):
            self.assertEqual(url, live.SERVER_URL + "/predict")
            with np.load(io.BytesIO(body), allow_pickle=False) as payload:
                self.assertEqual(set(payload.files), {"rgb", "depth", "mask", "K", "frame_id"})
                np.testing.assert_array_equal(payload["mask"], frame["mask"])
                self.assertEqual(payload["frame_id"].item(), frame["frame_id"])
            return {"ok": True, "frame_id": frame["frame_id"],
                    "T_cam_obj": transform.tolist(), "size_m": [.04, .05, .20],
                    "inference_ms": 80.0}

        # The default/GUI target can differ while an HTTP request is pending.
        with patch.object(live, "TARGET_PATH", "/World/blue_ceramic_plate"), \
                patch.object(live, "request_json", side_effect=respond) as request:
            result, preview = live.predict_frame(frame)
        request.assert_called_once()
        self.assertEqual(result["target_path"], "/World/tea_infuser")
        self.assertEqual(result["valid_target_depth_pixels"], 56)
        np.testing.assert_allclose(result["T_world_obj"], transform)
        self.assertEqual(preview.shape, (*frame["depth"].shape, 4))

    def test_saved_samples_use_object_name_and_preserve_that_objects_input(self):
        with TemporaryDirectory() as folder, patch.object(live, "INTEGRATION_DIR", Path(folder)):
            for target in ("/World/tea_cup", "/World/tea_infuser", "/World/blue_ceramic_plate"):
                frame = self.make_frame(target)
                result = {"target_path": target, "frame_id": frame["frame_id"]}
                destination = Path(live.save_sample_files(frame, result))
                self.assertEqual(destination.parent, Path(folder) / "outputs")
                self.assertTrue(destination.name.startswith("isaac-" + target.rsplit("/", 1)[-1] + "-"))
                self.assertEqual(json.loads((destination / "pose.json").read_text()), result)
                with np.load(destination / "frame.npz", allow_pickle=False) as payload:
                    np.testing.assert_array_equal(payload["mask"], frame["mask"])
                    np.testing.assert_array_equal(payload["rgb"], frame["rgb"])
                    self.assertEqual(payload["frame_id"].item(), frame["frame_id"])

    def test_target_switch_invalidates_pending_result_and_clears_previous_pose(self):
        client = live.LivePoseClient.__new__(live.LivePoseClient)
        client.target_paths = ("/World/tea_cup", "/World/tea_infuser")
        client.selection_paths = (live.ALL_TARGETS,) + client.target_paths
        client.target_path = client.target_paths[0]
        client._generation = 9
        client._condition = threading.Condition()
        client._pending_frame = (9, {"frame_id": 99})
        client._completed = (9, {"frame_id": 98}, "old result")
        client._last_renderer_id, client._next_capture = 42, 100.0
        client._arrivals = deque([10., 11.])
        client.latest_result, client._last_frame = {"target_path": client.target_path}, self.make_frame()
        client.latest_results = {client.target_path: client.latest_result}
        client.metrics, client.pose_text = SimpleNamespace(text="old"), SimpleNamespace(text="old")
        client.legend = SimpleNamespace(text="old")
        client._provider, client._set_status = Mock(), Mock()
        selected = SimpleNamespace(as_int=0, set_value=Mock())
        client.target_selector = SimpleNamespace(model=SimpleNamespace(get_item_value_model=lambda: selected))
        client.set_target("/World/tea_infuser")
        self.assertEqual(client.target_path, "/World/tea_infuser")
        self.assertEqual(client._generation, 10)
        self.assertIsNone(client._pending_frame)
        self.assertIsNone(client._completed)
        self.assertIsNone(client.latest_result)
        self.assertIsNone(client._last_frame)
        self.assertIsNone(client._last_renderer_id)
        self.assertEqual(list(client._arrivals), [])
        self.assertEqual(client._next_capture, 0.)
        self.assertEqual(client.pose_text.text, "")
        self.assertEqual(client.latest_results, {})
        selected.set_value.assert_called_once_with(2)
        client._provider.set_data_array.assert_called_once()


class CameraSelectionTests(unittest.TestCase):
    def make_client(self, *, enabled=True, target=live.ALL_TARGETS):
        client = live.LivePoseClient.__new__(live.LivePoseClient)
        client._alive, client._enabled = True, enabled
        client.camera_names = ("Camera", "Clair")
        client.camera_name, client.camera_path = "Camera", live.CAMERAS["Camera"]
        client.target_path = target
        client._generation = 9
        client._condition = threading.Condition()
        client._pending_frame = (9, {"frame_id": 99})
        client._completed = (9, {"frame_id": 98}, "old camera result")
        client.sensor = object()
        client._anchor, client._last_renderer_id = np.eye(4), 42
        client._arrivals = deque([10., 11.])
        client.latest_result, client._last_frame = {"old": True}, {"frame_id": 98}
        client.latest_results = {"/World/tea_cup": client.latest_result}
        client.metrics, client.pose_text = SimpleNamespace(text="old"), SimpleNamespace(text="old")
        client._provider, client._set_status = Mock(), Mock()
        selected = SimpleNamespace(as_int=0, set_value=Mock())
        client.camera_selector = SimpleNamespace(
            model=SimpleNamespace(get_item_value_model=lambda: selected))

        def release():
            # Old HTTP work must be invalidated before any capture is torn down.
            self.assertFalse(client._enabled)
            self.assertEqual(client._generation, 10)
            self.assertIsNone(client._pending_frame)
            self.assertIsNone(client._completed)
            self.assertEqual(client.camera_name, "Camera")
            client.sensor = None

        def resume():
            self.assertEqual(client.camera_name, "Clair")
            self.assertIsNone(client.sensor)
            self.assertIsNone(client.latest_result)
            self.assertEqual(client.latest_results, {})
            client._enabled = True

        client._release_sensor = Mock(side_effect=release)
        client.start = Mock(side_effect=resume)
        return client, selected

    def test_camera_switch_invalidates_old_capture_and_preserves_object_selection(self):
        for target in (live.ALL_TARGETS, "/World/tea_infuser"):
            with self.subTest(target=target):
                client, selected = self.make_client(target=target)
                client.set_camera("Clair")
                self.assertEqual(client.camera_path, live.CAMERAS["Clair"])
                self.assertEqual(client.target_path, target)
                self.assertIsNone(client.sensor)
                self.assertIsNone(client._last_frame)
                self.assertIsNone(client._anchor)
                self.assertIsNone(client._last_renderer_id)
                self.assertEqual(list(client._arrivals), [])
                self.assertEqual(client.pose_text.text, "")
                self.assertEqual(client._preview_rgba.shape, (2, 2, 4))
                client._provider.set_data_array.assert_called_once()
                client._release_sensor.assert_called_once()
                selected.set_value.assert_called_once_with(1)
                client.start.assert_called_once_with()
                self.assertTrue(client._enabled)

    def test_switching_while_paused_does_not_start_capture(self):
        client, _ = self.make_client(enabled=False)
        client.set_camera("Clair")
        client.start.assert_not_called()
        self.assertFalse(client._enabled)
        client._release_sensor.assert_called_once()
        self.assertIsNone(client.latest_result)
        self.assertEqual(client.latest_results, {})
        self.assertIn("Press Start", client._set_status.call_args.args[0])

    def test_selecting_current_camera_keeps_capture_and_pending_work(self):
        client, selected = self.make_client()
        original_sensor, original_pending = client.sensor, client._pending_frame
        client.set_camera("Camera")
        self.assertIs(client.sensor, original_sensor)
        self.assertIs(client._pending_frame, original_pending)
        self.assertEqual(client._generation, 9)
        self.assertTrue(client._enabled)
        client._release_sensor.assert_not_called()
        client.start.assert_not_called()
        selected.set_value.assert_not_called()

    def test_prediction_uses_captured_camera_path_and_world_transform(self):
        frame = PerObjectTests().make_frame()
        frame["camera_path"] = live.CAMERAS["Clair"]
        frame["T_world_optical"][:3, 3] = [1.2, -.3, .4]
        transform = np.eye(4)
        transform[:3, 3] = [.1, -.05, .8]
        response = dict(ok=True, frame_id=frame["frame_id"], T_cam_obj=transform.tolist(),
                        size_m=[.04, .05, .2], inference_ms=80.)
        with patch.object(live, "CAMERA_PATH", "/World/a_different_camera"), \
                patch.object(live, "request_json", return_value=response):
            result, _ = live.predict_frame(frame)
        self.assertEqual(result["camera_path"], live.CAMERAS["Clair"])
        np.testing.assert_allclose(result["T_world_obj"], frame["T_world_optical"] @ transform)

    def test_rendered_camera_view_is_inverted_and_converted_to_optical_metres(self):
        world_column = np.array([[0., -1., 0., 1234.],
                                 [1., 0., 0., -500.],
                                 [0., 0., 1., 250.],
                                 [0., 0., 0., 1.]])
        view_row = np.linalg.inv(world_column.T)
        expected = np.array([[0., 1., 0., 1.234],
                             [1., 0., 0., -.5],
                             [0., 0., -1., .25],
                             [0., 0., 0., 1.]])
        actual = live.rendered_camera_transform(
            {"cameraViewTransform": view_row.reshape(-1)}, .001)
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_three_object_results_share_the_captured_camera_selection(self):
        fixture = ThreeObjectTests()
        frame = fixture.make_group_frame()
        frame["camera_path"] = live.CAMERAS["Clair"]
        with patch.object(live, "CAMERA_PATH", "/World/a_different_camera"), \
                patch.object(live, "request_json", return_value=fixture.make_batch_response(frame)):
            result, _ = live.predict_frame(frame)
        self.assertEqual(result["camera_path"], live.CAMERAS["Clair"])
        self.assertEqual(len(result["objects"]), 3)
        for item in result["objects"].values():
            self.assertEqual(item["camera_path"], live.CAMERAS["Clair"])

    def test_missing_rendered_camera_pose_waits_for_a_frame(self):
        for params in ({}, {"cameraViewTransform": []}, {"cameraViewTransform": [0.] * 15}):
            with self.subTest(params=params), self.assertRaises(live.FrameNotReady):
                live.rendered_camera_transform(params, 1.)


class PredictionWorkerTests(unittest.TestCase):
    def make_client(self):
        client = live.LivePoseClient.__new__(live.LivePoseClient)
        client._condition = threading.Condition()
        client._alive = True
        client._pending_frame = client._completed = None
        return client

    def stop(self, client, worker):
        with client._condition:
            client._alive = False
            client._condition.notify()
        worker.join(timeout=2.)
        self.assertFalse(worker.is_alive(), "Prediction worker did not stop.")

    def submit(self, client, generation, frame):
        with client._condition:
            client._pending_frame = (generation, frame)
            client._condition.notify()

    def test_worker_processes_inflight_frame_then_newest_waiting_frame(self):
        client = self.make_client()
        first_started, third_started = threading.Event(), threading.Event()
        release_first, release_third = threading.Event(), threading.Event()
        processed = []
        first, second, third = ({"frame_id": index} for index in (1, 2, 3))

        def predict(frame):
            processed.append(frame["frame_id"])
            if frame is first:
                first_started.set()
                if not release_first.wait(timeout=2.):
                    raise RuntimeError("Test did not release first prediction.")
            elif frame is third:
                third_started.set()
                if not release_third.wait(timeout=2.):
                    raise RuntimeError("Test did not release third prediction.")
            return {"frame_id": frame["frame_id"]}, frame["frame_id"]

        with patch.object(live, "predict_frame", side_effect=predict):
            worker = threading.Thread(target=client._prediction_worker, daemon=True)
            worker.start()
            try:
                self.submit(client, 10, first)
                self.assertTrue(first_started.wait(timeout=2.))
                # Hold the condition while replacing frame 2 with frame 3:
                # no scheduling race can let the worker observe frame 2.
                with client._condition:
                    client._pending_frame = (10, second)
                    client._pending_frame = (11, third)
                    client._condition.notify()
                release_first.set()
                self.assertTrue(third_started.wait(timeout=2.))
                self.assertEqual(processed, [1, 3])
                with client._condition:
                    generation, frame, outcome = client._completed
                self.assertEqual(generation, 10)
                self.assertIs(frame, first)
                self.assertEqual(outcome, ({"frame_id": 1}, 1))
            finally:
                release_first.set()
                release_third.set()
                self.stop(client, worker)
        generation, frame, outcome = client._completed
        self.assertEqual(generation, 11)
        self.assertIs(frame, third)
        self.assertEqual(outcome, ({"frame_id": 3}, 3))

    def test_shutdown_wakes_worker_waiting_for_a_frame(self):
        entered_wait = threading.Event()

        class ObservedCondition(threading.Condition):
            def wait_for(self, predicate, timeout=None):
                entered_wait.set()
                return super().wait_for(predicate, timeout)

        client = self.make_client()
        client._condition = ObservedCondition()
        with patch.object(live, "predict_frame") as predict:
            worker = threading.Thread(target=client._prediction_worker, daemon=True)
            worker.start()
            self.assertTrue(entered_wait.wait(timeout=2.))
            self.stop(client, worker)
        predict.assert_not_called()
        self.assertIsNone(client._completed)

    def test_failed_prediction_retains_original_generation_and_frame(self):
        client = self.make_client()
        # After publishing an outcome the worker waits again. Observing that
        # second wait gives a deterministic completion barrier without sleeps.
        published = threading.Event()

        class ObservedCondition(threading.Condition):
            def wait_for(self, predicate, timeout=None):
                if client._completed is not None:
                    published.set()
                return super().wait_for(predicate, timeout)

        client._condition = ObservedCondition()
        frame = {"frame_id": 72, "target_path": "/World/tea_infuser"}
        error = RuntimeError("Server temporarily unavailable.")
        with patch.object(live, "predict_frame", side_effect=error):
            worker = threading.Thread(target=client._prediction_worker, daemon=True)
            worker.start()
            try:
                self.submit(client, 18, frame)
                self.assertTrue(published.wait(timeout=2.))
                with client._condition:
                    generation, captured, outcome = client._completed
                self.assertEqual(generation, 18)
                self.assertIs(captured, frame)
                self.assertIs(outcome, error)
            finally:
                self.stop(client, worker)


class ThreeObjectTests(unittest.TestCase):
    def make_group_frame(self):
        frame = PerObjectTests().make_frame()
        frame.pop("mask")
        frame.pop("valid_pixels")
        frame["target_path"] = live.ALL_TARGETS
        frame["T_world_optical"][:3, 3] = [1., 2., 3.]
        targets = []
        for index, path in enumerate(live.THREE_TARGET_PATHS):
            mask = np.zeros(frame["depth"].shape, dtype=np.uint8)
            mask[4 * index:4 * (index + 1)] = 1
            targets.append(dict(target_path=path, mask=mask, valid_pixels=int(mask.sum()),
                                matched_instances={index + 1: path}))
        frame["targets"], frame["skipped"] = targets, {}
        return frame

    def make_batch_response(self, frame):
        predictions = []
        for index, _ in enumerate(frame["targets"]):
            transform = np.eye(4)
            transform[:3, 3] = [.1 * index, -.05, .8]
            predictions.append(dict(ok=True, frame_id=frame["frame_id"],
                                    T_cam_obj=transform.tolist(), size_m=[.04, .05, .20],
                                    inference_ms=40.))
        return dict(ok=True, frame_id=frame["frame_id"], results=predictions,
                    inference_ms=120., precision="bf16")

    def test_one_snapshot_produces_three_distinct_object_masks(self):
        ids = np.repeat(np.arange(1, 4, dtype=np.uint32)[None, :], 60, axis=0)
        info = {"idToLabels": {str(i + 1): path for i, path in enumerate(live.THREE_TARGET_PATHS)}}
        targets, skipped = live.target_observations(
            ids, info, np.full(ids.shape, .8, dtype=np.float32), live.THREE_TARGET_PATHS)
        self.assertEqual(skipped, {})
        self.assertEqual([item["target_path"] for item in targets], list(live.THREE_TARGET_PATHS))
        for index, target in enumerate(targets):
            np.testing.assert_array_equal(target["mask"], ids == index + 1)
            self.assertEqual(target["valid_pixels"], 60)
        self.assertFalse(np.any(targets[0]["mask"] & targets[1]["mask"]))

    def test_unseen_and_insufficient_depth_objects_do_not_block_visible_object(self):
        ids = np.repeat(np.array([[1, 2]], dtype=np.uint32), 60, axis=0)
        info = {"idToLabels": {"1": live.THREE_TARGET_PATHS[0], "2": live.THREE_TARGET_PATHS[1]}}
        depth = np.ones(ids.shape, dtype=np.float32)
        depth[50:, 0] = 0  # Exactly 50 is a usable visible-object input.
        depth[49:, 1] = 0
        targets, skipped = live.target_observations(ids, info, depth, live.THREE_TARGET_PATHS)
        self.assertEqual([item["target_path"] for item in targets], [live.THREE_TARGET_PATHS[0]])
        self.assertEqual(targets[0]["valid_pixels"], 50)
        self.assertIn("49", skipped[live.THREE_TARGET_PATHS[1]])
        self.assertIn(live.THREE_TARGET_PATHS[2], skipped)

    def test_group_predictions_share_capture_metadata_but_not_masks_and_compose_preview(self):
        frame = self.make_group_frame()
        requests, overlays = [], []

        def respond(url, *, body):
            self.assertEqual(url, live.SERVER_URL + "/predict_batch")
            with np.load(io.BytesIO(body), allow_pickle=False) as payload:
                self.assertEqual(set(payload.files), {"rgb", "depth", "K", "masks", "frame_id"})
                for key in ("rgb", "depth", "K"):
                    np.testing.assert_array_equal(payload[key], frame[key])
                np.testing.assert_array_equal(payload["masks"],
                                              np.stack([target["mask"] for target in frame["targets"]]))
                self.assertEqual(payload["masks"].dtype, np.uint8)
                self.assertEqual(payload["frame_id"].item(), frame["frame_id"])
            requests.append(url)
            return self.make_batch_response(frame)

        def overlay(rgb, mask, K, transform, size, *, rgba=None, box_color, mask_color):
            index = len(overlays)
            self.assertEqual(len(requests), 1)  # One batch followed by all three overlays.
            self.assertIs(rgb, frame["rgb"])
            self.assertIs(K, frame["K"])
            self.assertIs(mask, frame["targets"][index]["mask"])
            if rgba is None:
                self.assertEqual(index, 0)
                rgba = np.full((*mask.shape, 4), 255, dtype=np.uint8)
            else:
                self.assertIs(rgba, overlays[-1])
                for previous in range(index):
                    np.testing.assert_array_equal(
                        rgba[0, previous, :3], live.OBJECT_COLORS[live.THREE_TARGET_PATHS[previous]])
            self.assertEqual(box_color, live.OBJECT_COLORS[frame["targets"][index]["target_path"]])
            self.assertEqual(mask_color, box_color)
            rgba[0, index, :3] = box_color
            overlays.append(rgba)
            return rgba

        with patch.object(live, "request_json", side_effect=respond) as request, \
                patch.object(live, "pose_preview", side_effect=overlay):
            result, preview = live.predict_frame(frame)
        request.assert_called_once()
        self.assertEqual(requests, [live.SERVER_URL + "/predict_batch"])
        self.assertEqual(set(result["objects"]), set(live.THREE_TARGET_PATHS))
        self.assertEqual(result["inference_ms"], 120.)
        self.assertEqual(result["precision"], "bf16")
        self.assertEqual(result["frame_id"], frame["frame_id"])
        self.assertEqual(result["sample_time_utc"], frame["sample_time_utc"])
        self.assertEqual(result["sample_sim_time_s"], frame["sim_time_s"])
        self.assertEqual(len(overlays), 3)
        for index, path in enumerate(live.THREE_TARGET_PATHS):
            item = result["objects"][path]
            self.assertEqual(item["target_path"], path)
            self.assertEqual(item["frame_id"], frame["frame_id"])
            self.assertEqual(item["sample_time_utc"], frame["sample_time_utc"])
            self.assertEqual(item["sample_sim_time_s"], frame["sim_time_s"])
            self.assertEqual(item["renderer_frame_id"], frame["renderer_frame_id"])
            self.assertEqual(item["camera_path"], live.CAMERA_PATH)
            self.assertEqual(item["valid_target_depth_pixels"], frame["targets"][index]["valid_pixels"])
            np.testing.assert_array_equal(item["K"], frame["K"])
            self.assertEqual(item["image_size_hw"], list(frame["depth"].shape))
            np.testing.assert_allclose(item["T_world_obj"], frame["T_world_optical"] @ item["T_cam_obj"])
            np.testing.assert_array_equal(preview[0, index, :3], live.OBJECT_COLORS[path])

    def test_batch_response_with_missing_or_extra_predictions_is_rejected(self):
        frame = self.make_group_frame()
        for count in (0, 2, 4):
            with self.subTest(count=count):
                response = self.make_batch_response(frame)
                response["results"] = (response["results"] * 2)[:count]
                with patch.object(live, "request_json", return_value=response) as request, \
                        patch.object(live, "pose_preview") as overlay:
                    with self.assertRaisesRegex(ValueError, "batched prediction"):
                        live.predict_frame(frame)
                request.assert_called_once()
                overlay.assert_not_called()

    def test_batch_response_for_a_different_frame_is_rejected_before_overlay(self):
        frame = self.make_group_frame()
        response = self.make_batch_response(frame)
        response["frame_id"] += 1
        with patch.object(live, "request_json", return_value=response), \
                patch.object(live, "pose_preview") as overlay:
            with self.assertRaisesRegex(ValueError, "batched prediction"):
                live.predict_frame(frame)
        overlay.assert_not_called()

    def test_individual_prediction_for_a_different_frame_is_rejected(self):
        frame = self.make_group_frame()
        response = self.make_batch_response(frame)
        response["results"][0]["frame_id"] += 1
        with patch.object(live, "request_json", return_value=response), \
                patch.object(live, "pose_preview") as overlay:
            with self.assertRaisesRegex(ValueError, "Unexpected response for frame"):
                live.predict_frame(frame)
        overlay.assert_not_called()

    def test_partial_group_uses_one_batch_and_preserves_skipped_objects(self):
        frame = self.make_group_frame()
        frame["targets"] = frame["targets"][:1]
        frame["skipped"] = {path: "not visible" for path in live.THREE_TARGET_PATHS[1:]}
        with patch.object(live, "request_json", return_value=self.make_batch_response(frame)) as request:
            result, preview = live.predict_frame(frame)
        request.assert_called_once()
        self.assertEqual(set(result["objects"]), {live.THREE_TARGET_PATHS[0]})
        self.assertEqual(result["skipped"], frame["skipped"])
        self.assertEqual(preview.shape, (*frame["depth"].shape, 4))

    def test_group_sample_stores_one_capture_with_stacked_masks_and_all_poses(self):
        frame = self.make_group_frame()
        result = dict(frame_id=frame["frame_id"], objects={
            target["target_path"]: dict(target_path=target["target_path"], frame_id=frame["frame_id"])
            for target in frame["targets"]}, skipped={})
        with TemporaryDirectory() as folder, patch.object(live, "INTEGRATION_DIR", Path(folder)):
            destination = Path(live.save_sample_files(frame, result))
            self.assertTrue(destination.name.startswith("isaac-all-three-"))
            self.assertEqual(json.loads((destination / "pose.json").read_text()), result)
            with np.load(destination / "frame.npz", allow_pickle=False) as payload:
                self.assertEqual(set(payload.files), {"rgb", "depth", "masks", "target_paths", "K", "frame_id"})
                for key in ("rgb", "depth", "K"):
                    np.testing.assert_array_equal(payload[key], frame[key])
                self.assertEqual(payload["frame_id"].item(), frame["frame_id"])
                self.assertEqual(payload["target_paths"].tolist(), list(live.THREE_TARGET_PATHS))
                np.testing.assert_array_equal(payload["masks"], np.stack([item["mask"] for item in frame["targets"]]))

    def test_actual_preview_preserves_all_three_colored_overlays(self):
        rgb = np.full((80, 180, 3), 90, dtype=np.uint8)
        K = np.array([[100., 0, 90], [0, 100., 40], [0, 0, 1]])
        preview = None
        for index, path in enumerate(live.THREE_TARGET_PATHS):
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            mask[5:13, 3 + 60 * index:11 + 60 * index] = 1
            transform = np.eye(4)
            transform[:3, 3] = [-.6 + .6 * index, 0., 1.]
            color = live.OBJECT_COLORS[path]
            preview = live.pose_preview(rgb, mask, K, transform, np.full(3, .1),
                                        rgba=preview, box_color=color, mask_color=color)
        for index, path in enumerate(live.THREE_TARGET_PATHS):
            np.testing.assert_array_equal(preview[5, 3 + 60 * index, :3], live.OBJECT_COLORS[path])
        np.testing.assert_array_equal(rgb, np.full(rgb.shape, 90, dtype=np.uint8))
        self.assertTrue(preview.flags.c_contiguous)

    def test_accepting_partial_group_removes_previous_unavailable_object_poses(self):
        client = live.LivePoseClient.__new__(live.LivePoseClient)
        client._arrivals, client._last_log = deque(), float("inf")
        client._provider, client._set_status = Mock(), Mock()
        client.metrics, client.pose_text = SimpleNamespace(text=""), SimpleNamespace(text="")
        frame = self.make_group_frame()
        client.height, client.width = frame["depth"].shape
        client.latest_results = {path: {"old": True} for path in live.THREE_TARGET_PATHS}
        client.target_path = live.ALL_TARGETS
        client.target_paths = live.THREE_TARGET_PATHS
        cup = live.THREE_TARGET_PATHS[0]
        result = dict(objects={cup: dict(T_world_obj=np.eye(4).tolist())},
                      skipped={path: "unavailable" for path in live.THREE_TARGET_PATHS[1:]},
                      inference_ms=80., request_and_preview_ms=90.)
        preview = np.zeros((*frame["depth"].shape, 4), dtype=np.uint8)
        client._accept_result(frame, result, preview)
        self.assertEqual(set(client.latest_results), {cup})
        self.assertIs(client.latest_result, result)
        self.assertIs(client._last_frame, frame)
        self.assertIn("1/3 objects", client._set_status.call_args.args[0])
        self.assertIn("tea_infuser", client._set_status.call_args.args[0])
        client._provider.set_data_array.assert_called_once()


class CleanupTests(unittest.TestCase):
    def make_client(self):
        events = []
        owned = "/Render/OmniverseKit/HydraTextures/camera_sensor_owned"
        viewport = "/Render/OmniverseKit/HydraTextures/viewport"
        products = SimpleNamespace(name="products", targetPathList=Targets([viewport, owned]))
        unrelated = SimpleNamespace(name="camera", targetPathList=Targets([owned]))
        relationships = {
            "/Render/Settings.products": products,
            "/Render/Settings.camera": unrelated,
        }

        class Root:
            def GetRelationshipAtPath(self, path):
                return relationships.get(path)

            def Traverse(self, prefix, callback):
                events.append("product-cleanup")
                self_prefix = str(prefix).rstrip("/") + "/"
                for path in relationships:
                    if path.startswith(self_prefix):
                        callback(path)

        class Sublayers(list):
            def remove(self, value):
                events.append("layer-remove")
                super().remove(value)

        root = Root()
        session = SimpleNamespace(subLayerPaths=Sublayers(["unrelated-session", "f2g-session"]))
        stage = SimpleNamespace(GetRootLayer=lambda: root, GetSessionLayer=lambda: session)
        sensor = SimpleNamespace(
            render_product=SimpleNamespace(GetPath=lambda: owned),
            _invalidate_sensor=Mock(side_effect=lambda: events.append("invalidate")),
        )
        client = live.LivePoseClient.__new__(live.LivePoseClient)
        client.sensor, client.stage = sensor, stage
        client.Sdf = SimpleNamespace(Path=str)
        client.camera_wrapper = object()
        client.layer = SimpleNamespace(identifier="f2g-session")
        return client, sensor, events, products, unrelated, viewport, session

    def test_retained_sensor_is_invalidated_before_layer_removal(self):
        client, retained_sensor, events, _, _, _, session = self.make_client()
        client._release_sensor()
        retained_sensor._invalidate_sensor.assert_called_once_with()
        self.assertEqual(events, ["invalidate", "product-cleanup", "layer-remove"])
        self.assertIsNone(client.sensor)
        self.assertIsNone(client.camera_wrapper)
        self.assertIsNone(client.layer)
        self.assertEqual(session.subLayerPaths, ["unrelated-session"])

    def test_only_owned_product_target_is_removed(self):
        client, _, _, products, unrelated, viewport, _ = self.make_client()
        original_unrelated = unrelated.targetPathList.items[:]
        client._release_sensor()
        self.assertEqual(products.targetPathList.items, [viewport])
        self.assertEqual(unrelated.targetPathList.items, original_unrelated)

    def test_release_is_idempotent(self):
        client, sensor, events, _, _, _, _ = self.make_client()
        client._release_sensor()
        client._release_sensor()
        sensor._invalidate_sensor.assert_called_once_with()
        self.assertEqual(events.count("layer-remove"), 1)

    def test_camera_parameters_detach_before_sensor_invalidation(self):
        client, sensor, events, _, _, _, _ = self.make_client()
        parameters = SimpleNamespace(detach=Mock(side_effect=lambda: events.append("params-detach")))
        client._camera_params = parameters
        client._release_sensor()
        self.assertEqual(events, ["params-detach", "invalidate", "product-cleanup", "layer-remove"])
        self.assertIsNone(client._camera_params)
        client._release_sensor()
        parameters.detach.assert_called_once_with()
        sensor._invalidate_sensor.assert_called_once_with()


@unittest.skipIf(Sdf is None, "Optional bundled USD Python is not on this interpreter's path")
class UsdProductListTests(unittest.TestCase):
    def test_cleanup_preserves_explicit_and_nonexplicit_product_list_operations(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                stage = Usd.Stage.CreateInMemory()
                settings = stage.DefinePrim("/Render/Settings", "RenderSettings")
                relationship = settings.CreateRelationship("products")
                viewport = Sdf.Path("/Render/Viewport")
                owned = Sdf.Path("/Render/F2G")
                if explicit:
                    relationship.SetTargets([viewport])
                else:
                    relationship.AddTarget(viewport)
                baseline = stage.GetRootLayer().ExportToString()
                relationship.AddTarget(owned)
                sensor = SimpleNamespace(
                    render_product=SimpleNamespace(GetPath=lambda: owned),
                    _invalidate_sensor=Mock(),
                )
                client = live.LivePoseClient.__new__(live.LivePoseClient)
                client.stage, client.Sdf, client.sensor = stage, Sdf, sensor
                client.camera_wrapper = client.layer = None
                client._release_sensor()
                self.assertEqual(stage.GetRootLayer().ExportToString(), baseline)


if __name__ == "__main__":
    unittest.main()
