"""External masks must retain their RGB-D capture and never use simulator labels."""

import asyncio
from collections import deque
import importlib.util
import io
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np


spec = importlib.util.spec_from_file_location(
    "f2g_external_live", Path(__file__).resolve().parents[1] / "isaac_f2g_live.py")
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)
CUP, INFUSER = live.THREE_TARGET_PATHS[:2]


class ExternalSegmenterTests(unittest.TestCase):
    def make_client(self, segmenter):
        client = live.LivePoseClient.__new__(live.LivePoseClient)
        client.segmenter = segmenter
        client.height, client.width = 12, 16
        client.camera_name, client.camera_path = "Clair", live.CAMERAS["Clair"]
        client.target_paths, client.target_path = (CUP, INFUSER), live.ALL_TARGETS
        client._last_renderer_id, client._sequence = None, 36
        client._condition = threading.Condition()
        client._generation, client._pending_frame = 7, None
        client._set_status = Mock()
        client.latest_result, client._last_mask_received = None, 0.0
        client.K = np.array([[32, 0, 8], [0, 31, 6], [0, 0, 1]], dtype=np.float32)
        client.stage = object()
        client.UsdGeom = SimpleNamespace(GetStageMetersPerUnit=lambda _: 1.)
        client.timeline = SimpleNamespace(get_current_time=lambda: 12.5)
        client._check_fixed_camera = Mock(side_effect=AssertionError("Use rendered wrist pose."))
        rgb = np.arange(12*16*4, dtype=np.uint8).reshape(12, 16, 4)
        depth = np.full((12, 16, 1), .8, dtype=np.float32)
        arrays = {"rgb": rgb, "distance_to_image_plane": depth}
        client.sensor = SimpleNamespace(get_data=Mock(
            side_effect=lambda name: (arrays[name], {"frameId": 91})))
        view = np.eye(4)
        view[3, :3] = [-1., -2., -3.]
        client._camera_params = SimpleNamespace(get_data=Mock(
            return_value={"cameraViewTransform": view}))
        return client, arrays

    def masks(self, shape=(12, 16)):
        cup = np.zeros(shape, np.uint8)
        infuser = np.zeros(shape, np.uint8)
        infuser[2:10, 5:12] = 1
        return {CUP: cup, INFUSER: infuser}

    def captured_frame(self, client):
        frame = client._capture()
        frame["mask_rgb_header"] = {
            "stamp": {"sec": 12, "nanosec": 500_000_000},
            "frame_id": "f2g_clair_optical_test_session_0"}
        return frame

    def test_external_capture_reads_only_rgb_depth_and_rendered_camera_pose(self):
        for segmenter in ("sam", "yolo"):
            with self.subTest(segmenter=segmenter):
                client, arrays = self.make_client(segmenter)
                expected_rgb = arrays["rgb"][..., :3].copy()
                expected_K = client.K.copy()
                expected_pose = np.diag([1., -1., -1., 1.])
                expected_pose[:3, 3] = [1., 2., 3.]
                with patch.object(live, "target_observations", side_effect=AssertionError(
                        "External capture must not use instance labels.")), \
                        patch.object(live, "object_semantic_label", side_effect=AssertionError(
                            "External capture must not look up semantics.")):
                    frame = client._capture()
                self.assertEqual(client.sensor.get_data.call_args_list,
                                 [call("rgb"), call("distance_to_image_plane")])
                client._camera_params.get_data.assert_called_once_with()
                client._check_fixed_camera.assert_not_called()
                for name in ("mask", "targets", "matched_instances"):
                    self.assertNotIn(name, frame)
                self.assertEqual(frame["mask_source"], live.MASK_SOURCES[segmenter])
                self.assertEqual((frame["frame_id"], frame["renderer_frame_id"]), (37, 91))
                self.assertEqual(frame["camera_path"], live.CAMERAS["Clair"])
                arrays["rgb"][:] = 0
                arrays["distance_to_image_plane"][:] = 99
                client.K[:] = 0
                client._camera_params.get_data.return_value["cameraViewTransform"][:] = 0
                np.testing.assert_array_equal(frame["rgb"], expected_rgb)
                np.testing.assert_array_equal(frame["depth"], np.full((12, 16), .8, np.float32))
                np.testing.assert_array_equal(frame["K"], expected_K)
                np.testing.assert_allclose(frame["T_world_optical"], expected_pose)

    def test_delayed_masks_queue_original_snapshot_and_empty_cup_does_not_block_infuser(self):
        for segmenter in ("sam", "yolo"):
            with self.subTest(segmenter=segmenter):
                client, arrays = self.make_client(segmenter)
                frame = self.captured_frame(client)
                masks = self.masks()
                # Exactly 50 valid pixels is sufficient for this object's own mask.
                frame["depth"][2, 5:11] = 0
                captured = {key: frame[key].copy() for key in ("rgb", "depth", "K", "T_world_optical")}
                client._mask_bridge = SimpleNamespace(poll=Mock(return_value=(frame, masks)))
                # Live sensor/calibration data has moved on by the time segmentation returns.
                arrays["rgb"][:] = 0
                arrays["distance_to_image_plane"][:] = 0
                client.K[:] = 0
                client.sensor.get_data = Mock(side_effect=AssertionError("Do not recapture."))
                with patch.object(live, "target_observations", side_effect=AssertionError(
                        "External masks must not fall back to ground truth.")):
                    client._receive_masks()
                client._mask_bridge.poll.assert_called_once_with("clair", (CUP, INFUSER))
                generation, queued = client._pending_frame
                self.assertEqual(generation, 7)
                self.assertIs(queued, frame)
                self.assertEqual([target["target_path"] for target in queued["targets"]], [INFUSER])
                self.assertEqual(queued["targets"][0]["valid_pixels"], 50)
                self.assertEqual(queued["targets"][0]["matched_instances"], {})
                self.assertIs(queued["targets"][0]["mask"], masks[INFUSER])
                self.assertIn(CUP, queued["skipped"])
                for key, expected in captured.items():
                    np.testing.assert_array_equal(queued[key], expected)
                self.assertEqual(queued["mask_source"], live.MASK_SOURCES[segmenter])
                self.assertEqual(queued["mask_rgb_header"]["frame_id"],
                                 "f2g_clair_optical_test_session_0")

    def test_absent_or_all_empty_external_masks_never_queue_simulator_fallback(self):
        for segmenter in ("sam", "yolo"):
            for returned in (False, True):
                with self.subTest(segmenter=segmenter, returned=returned):
                    client, _ = self.make_client(segmenter)
                    frame = self.captured_frame(client)
                    empty = {path: np.zeros((12, 16), np.uint8) for path in (CUP, INFUSER)}
                    client._mask_bridge = SimpleNamespace(poll=Mock(
                        return_value=(frame, empty) if returned else None),
                        publishers_present=Mock(return_value=False))
                    client.sensor.get_data = Mock(side_effect=AssertionError("No recapture/fallback."))
                    with patch.object(live, "target_observations", side_effect=AssertionError(
                            "No simulator fallback.")):
                        client._receive_masks()
                    self.assertIsNone(client._pending_frame)
                    self.assertNotIn("targets", frame)
                    client.sensor.get_data.assert_not_called()

    def test_missing_producer_status_is_distinct_from_waiting_for_live_masks(self):
        client, _ = self.make_client('sam')
        client._mask_bridge = SimpleNamespace(poll=Mock(return_value=None),
                                             publishers_present=Mock(return_value=False))
        client._receive_masks()
        self.assertIn('restart the combined launch', client._set_status.call_args.args[0])
        client._mask_bridge.publishers_present.return_value = True
        client._receive_masks()
        self.assertIn('Draw object boxes', client._set_status.call_args.args[0])
        self.assertIsNone(client._pending_frame)

    def test_pointcloud_uses_matched_masks_even_without_pose_server_or_visible_objects(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                client, _ = self.make_client('sam')
                frame = self.captured_frame(client)
                masks = self.masks()
                if empty:
                    masks = {path: np.zeros((12, 16), np.uint8) for path in (CUP, INFUSER)}
                client._pose_publisher, client._provider = Mock(), Mock()
                client._mask_bridge = SimpleNamespace(poll=Mock(return_value=(frame, masks)))
                client._receive_masks(server_ready=False)
                client._pose_publisher.publish_pointcloud.assert_called_once_with(frame, masks)
                client._pose_publisher.publish.assert_not_called()
                self.assertEqual(client._pose_publisher.camera_name, 'clair')
                self.assertIsNone(client._pending_frame)

    def test_pointcloud_gets_both_object_masks_when_pose_preview_selects_one(self):
        client, _ = self.make_client('sam')
        client.target_path = CUP
        frame, masks = self.captured_frame(client), self.masks()
        masks[CUP][1:9, 2:9] = 1
        client._pose_publisher = Mock()
        client._mask_bridge = SimpleNamespace(poll=Mock(return_value=(frame, masks)))
        client._receive_masks()
        client._mask_bridge.poll.assert_called_once_with('clair', (CUP, INFUSER))
        client._pose_publisher.publish_pointcloud.assert_called_once_with(frame, masks)
        self.assertEqual(client._pending_frame[1]['target_path'], CUP)

    def test_native_pointcloud_is_published_before_missing_pose_targets_are_rejected(self):
        for visible in (False, True):
            with self.subTest(visible=visible):
                client, arrays = self.make_client('isaac')
                ids = np.zeros((12, 16), np.uint32)
                if visible:
                    ids[:, :8], ids[:, 8:] = 1, 2
                arrays['instance_segmentation'] = ids
                client.sensor.get_data.side_effect = lambda name: (
                    arrays[name], {'frameId': 91, 'idToLabels': {'1': CUP, '2': INFUSER}})
                client._pose_publisher = Mock()
                if visible:
                    client._capture()
                else:
                    with self.assertRaises(live.FrameNotReady):
                        client._capture()
                client._pose_publisher.publish_pointcloud.assert_called_once()
                frame, masks = client._pose_publisher.publish_pointcloud.call_args.args
                self.assertEqual(frame['frame_id'], 37)
                np.testing.assert_array_equal(masks[CUP], ids == 1)
                np.testing.assert_array_equal(masks[INFUSER], ids == 2)

    def test_fresh_masks_keep_status_between_arrivals_before_first_pose(self):
        for server_ready in (False, True):
            with self.subTest(server_ready=server_ready):
                client, _ = self.make_client('yolo')
                frame = self.captured_frame(client)
                client._provider = Mock()
                client._mask_bridge = SimpleNamespace(
                    poll=Mock(side_effect=[(frame, self.masks()), None, None]),
                    publishers_present=Mock(return_value=True))
                with patch.object(live.time, 'perf_counter', return_value=100.):
                    client._receive_masks(server_ready=server_ready)
                if not server_ready:
                    self.assertIn('Waiting for the F2G server', client._set_status.call_args.args[0])
                client._set_status.reset_mock()
                with patch.object(live.time, 'perf_counter', return_value=101.):
                    client._receive_masks(server_ready=server_ready)
                client._set_status.assert_not_called()
                self.assertIsNone(client.latest_result)
                with patch.object(live.time, 'perf_counter', return_value=103.):
                    client._receive_masks(server_ready=server_ready)
                self.assertIn('Waiting for new', client._set_status.call_args.args[0])

    def test_discarded_capture_generation_does_not_keep_old_mask_freshness(self):
        client, _ = self.make_client('sam')
        client.latest_result = object()
        client._last_mask_received = 100.
        client._mask_bridge = SimpleNamespace(
            clear=Mock(), poll=Mock(return_value=None), publishers_present=Mock(return_value=True))
        client._discard_pending()
        with patch.object(live.time, 'perf_counter', return_value=101.):
            client._receive_masks()
        self.assertIn('Waiting for new', client._set_status.call_args.args[0])
        client._mask_bridge.clear.assert_called_once_with()

    def test_single_and_batch_predictions_preserve_mask_source_and_rgb_header(self):
        for segmenter in ("sam", "yolo"):
            for grouped in (False, True):
                with self.subTest(segmenter=segmenter, grouped=grouped):
                    client, _ = self.make_client(segmenter)
                    frame = self.captured_frame(client)
                    targets, skipped = live.external_observations(
                        self.masks(), frame["depth"], (CUP, INFUSER))
                    frame.update(dict(targets=targets, skipped=skipped) if grouped else targets[0])
                    transform = np.eye(4)
                    transform[:3, 3] = [.1, -.05, .8]
                    prediction = dict(ok=True, frame_id=frame["frame_id"],
                                      T_cam_obj=transform.tolist(), size_m=[.04, .05, .20],
                                      inference_ms=40.)

                    def respond(url, *, body):
                        self.assertEqual(url, live.SERVER_URL + ("/predict_batch" if grouped else "/predict"))
                        with np.load(io.BytesIO(body), allow_pickle=False) as payload:
                            for key in ("rgb", "depth", "K"):
                                np.testing.assert_array_equal(payload[key], frame[key])
                            expected_masks = np.stack([targets[0]["mask"]]) if grouped else targets[0]["mask"]
                            np.testing.assert_array_equal(payload["masks" if grouped else "mask"], expected_masks)
                            self.assertEqual(payload["frame_id"].item(), frame["frame_id"])
                        return (dict(ok=True, frame_id=frame["frame_id"], results=[prediction.copy()],
                                     inference_ms=40., precision="bf16") if grouped else prediction.copy())

                    with patch.object(live, "request_json", side_effect=respond) as request:
                        result, preview = live.predict_frame(frame)
                    request.assert_called_once()
                    self.assertEqual(result["mask_source"], live.MASK_SOURCES[segmenter])
                    item = result["objects"][INFUSER] if grouped else result
                    self.assertEqual(item["mask_source"], live.MASK_SOURCES[segmenter])
                    self.assertEqual(item["mask_rgb_header"], frame["mask_rgb_header"])
                    self.assertEqual(item["valid_target_depth_pixels"], 56)
                    np.testing.assert_allclose(item["T_world_obj"], frame["T_world_optical"] @ transform)
                    self.assertEqual(preview.shape, (12, 16, 4))

    def test_clock_rewind_invalidates_results_and_masks_before_polling_or_capture(self):
        for segmenter in ("isaac", "sam", "yolo"):
            with self.subTest(segmenter=segmenter):
                client, _ = self.make_client(segmenter)
                old_frame = {"sim_time_s": 12.5}
                client._alive = client._enabled = True
                client._last_sim_time = 12.5
                client._last_renderer_id = 91
                client._next_capture = float("inf")
                client._last_wait_log = float("inf")
                client._arrivals = deque([10., 11.])
                client._pending_frame = (7, old_frame)
                client._completed = (7, old_frame, ({"ok": True}, None))
                client.context = SimpleNamespace(get_stage=lambda: client.stage)
                client.timeline = SimpleNamespace(is_playing=lambda: True,
                                                 get_current_time=lambda: 0.)
                client._accept_result, client._check_fixed_camera = Mock(), Mock()
                client._capture = Mock(side_effect=live.FrameNotReady("Renderer warming up."))
                waiting_masks = [(old_frame, self.masks())]

                def poll(*_args):
                    self.assertEqual(client._generation, 8)
                    self.assertIsNone(client._pending_frame)
                    self.assertIsNone(client._completed)
                    self.assertFalse(waiting_masks)
                    return None

                bridge = SimpleNamespace(clear=Mock(side_effect=waiting_masks.clear),
                                         poll=Mock(side_effect=poll),
                                         publishers_present=Mock(return_value=True))
                client._mask_bridge = None if segmenter == "isaac" else bridge
                ticks = 0

                async def update():
                    nonlocal ticks
                    ticks += 1
                    if ticks == 2:
                        client._alive = client._enabled = False

                client.app = SimpleNamespace(post_update_async=update)
                with patch.object(live, "request_json", return_value={
                        "ready": True, "batch_supported": True}):
                    asyncio.run(client._run())
                client._accept_result.assert_not_called()
                client._capture.assert_called_once_with()
                self.assertEqual(client._generation, 8)
                self.assertEqual(client._last_sim_time, 0.)
                self.assertEqual(client._last_renderer_id, 91)
                self.assertEqual(client._next_capture, 0.)
                self.assertFalse(client._arrivals)
                self.assertIsNone(client._pending_frame)
                self.assertIsNone(client._completed)
                if segmenter != "isaac":
                    bridge.clear.assert_called_once_with()
                    bridge.poll.assert_called_once_with("clair", (CUP, INFUSER))


if __name__ == "__main__":
    unittest.main()
