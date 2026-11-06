"""Camera segmentation stays live while the separately started pose server is absent."""

import asyncio
from collections import deque
import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

import numpy as np


spec = importlib.util.spec_from_file_location(
    "f2g_late_start_live", Path(__file__).resolve().parents[1] / "isaac_f2g_live.py")
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)
CUP, INFUSER = live.THREE_TARGET_PATHS[:2]


class LateServerTests(unittest.TestCase):
    async def exercise(self, segmenter, responses):
        client = live.LivePoseClient.__new__(live.LivePoseClient)
        client.segmenter = segmenter
        client._alive = client._enabled = True
        client._condition = threading.Condition()
        client._generation = 0
        client._pending_frame = client._completed = None
        client._last_sim_time = client._last_renderer_id = None
        client._next_capture = 0.
        client._last_log = client._last_wait_log = float("inf")
        client._last_mask_received = 0.0
        client._arrivals = deque()
        client.camera_name, client.camera_path = "Camera", live.CAMERAS["Camera"]
        client.target_paths, client.target_path = (CUP, INFUSER), live.ALL_TARGETS
        client.height, client.width = 8, 16
        client.stage = object()
        client.context = SimpleNamespace(get_stage=lambda: client.stage)
        client.sensor = None
        client.latest_result = client._last_frame = None
        client.latest_results = {}
        client._provider, client._set_status = Mock(), Mock()
        client.metrics, client.pose_text = SimpleNamespace(text=""), SimpleNamespace(text="")
        client._check_fixed_camera = Mock()
        client._accept_result = Mock()
        client.pause = Mock(wraps=client.pause)
        state = dict(tick=0, ready=False)
        published, polled, pose_attempts, health_jobs = [], [], [], []
        waiting_masks = []
        offline_frames_during_health = []
        masks = {CUP: np.zeros((8, 16), np.uint8), INFUSER: np.zeros((8, 16), np.uint8)}
        masks[CUP][:, :8] = 1
        masks[INFUSER][:, 8:] = 1

        def capture():
            return dict(rgb=np.full((8, 16, 3), 90, np.uint8),
                        depth=np.ones((8, 16), np.float32), K=np.eye(3),
                        T_world_optical=np.eye(4), frame_id=state["tick"],
                        renderer_frame_id=state["tick"], sim_time_s=state["tick"]*.25,
                        camera_path=client.camera_path, sample_time_utc="2026-11-06T00:00:00Z",
                        mask_source=live.MASK_SOURCES[segmenter])

        def submit(camera, frame):
            published.append((state["tick"], state["ready"], camera))
            waiting_masks[:] = [(frame, masks)]
            if not state["ready"] and any(not job[0].done() for job in health_jobs):
                offline_frames_during_health.append(frame["frame_id"])

        def poll(camera, paths):
            polled.append((state["tick"], state["ready"]))
            self.assertEqual((camera, tuple(paths)), ("camera", (CUP, INFUSER)))
            return waiting_masks.pop() if waiting_masks else None

        client._mask_bridge = SimpleNamespace(submit=Mock(side_effect=submit),
                                             poll=Mock(side_effect=poll),
                                             publishers_present=Mock(return_value=True),
                                             clear=Mock(side_effect=waiting_masks.clear))
        client._setup_sensor = Mock(side_effect=lambda: setattr(client, "sensor", object()))
        client._capture = Mock(side_effect=capture)
        client.timeline = SimpleNamespace(is_playing=lambda: True,
                                         get_current_time=lambda: state["tick"]*.25)
        loop = asyncio.get_running_loop()

        def health_executor(_executor, _function, *_args):
            # Deliberately leave every request pending for several render ticks.
            # Awaiting this future in _run would deadlock the mock renderer.
            future = loop.create_future()
            index = min(len(health_jobs), len(responses)-1)
            health_jobs.append((future, state["tick"]+3, responses[index]))
            return future

        async def update():
            state["tick"] += 1
            if client._pending_frame is not None:
                self.assertTrue(state["ready"], "A pose was queued before the server became ready.")
                pose_attempts.append(client._pending_frame)
                generation, frame = client._pending_frame
                client._pending_frame = None
                client._completed = (generation, frame, ({"ok": True}, None))
            for future, ready_tick, response in health_jobs:
                if not future.done() and state["tick"] >= ready_tick:
                    if isinstance(response, Exception):
                        future.set_exception(response)
                    else:
                        state["ready"] = bool(response.get("ready"))
                        future.set_result(response)
            if state["tick"] >= 48:
                client._alive = client._enabled = False
            await asyncio.sleep(0)

        client.app = SimpleNamespace(post_update_async=update)
        try:
            with patch.object(loop, "run_in_executor", side_effect=health_executor), \
                    patch.object(live.time, "perf_counter", side_effect=lambda: state["tick"]*.25):
                await asyncio.wait_for(client._run(), timeout=.5)
        finally:
            for future, _, _ in health_jobs:
                if not future.done():
                    future.cancel()
                elif not future.cancelled():
                    future.exception()  # Retrieve an exception even if a failed test exits early.
        client.pause.assert_not_called()
        client._setup_sensor.assert_called_once_with()
        self.assertGreaterEqual(len(offline_frames_during_health), 2,
                                "Pending health requests must not block camera publishing.")
        self.assertGreaterEqual(sum(not ready for _, ready, _ in published), 2)
        self.assertGreaterEqual(sum(not ready for _, ready in polled), 2)
        return client, published, pose_attempts, health_jobs

    def test_unavailable_server_does_not_pause_capture_or_queue_pose_work(self):
        for segmenter in ("sam", "yolo"):
            with self.subTest(segmenter=segmenter):
                _, _, attempts, jobs = asyncio.run(self.exercise(segmenter, [URLError("Connection refused")]))
                self.assertFalse(attempts)
                self.assertGreaterEqual(len(jobs), 2, "The client must retry without pressing Start.")

    def test_late_server_becomes_ready_and_pose_requests_resume_automatically(self):
        for segmenter in ("sam", "yolo"):
            with self.subTest(segmenter=segmenter):
                client, published, attempts, jobs = asyncio.run(self.exercise(segmenter, [
                    URLError("Connection refused"), {"ready": False},
                    {"ready": True, "batch_supported": True}]))
                self.assertGreaterEqual(len(jobs), 3)
                self.assertTrue(attempts, "Ready server must enable pose work without manual Start.")
                self.assertTrue(any(ready for _, ready, _ in published))
                client._accept_result.assert_called()


if __name__ == "__main__":
    unittest.main()
