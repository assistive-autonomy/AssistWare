"""Check startup service waits without importing Isaac or ROS."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


class StartupWaitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "scripts/fr3_node.py"
        tree = ast.parse(source.read_text())
        attach = next(node for node in tree.body
                      if isinstance(node, ast.AsyncFunctionDef) and node.name == "_attach_async")
        wait = next(node for node in attach.body
                    if isinstance(node, ast.AsyncFunctionDef) and node.name == "wait_for")
        self.state = SimpleNamespace(now=0, queued=False, done=False, updates=0)
        self.stage = object()
        self.context = SimpleNamespace(get_stage=lambda: self.stage)
        self.timeline = SimpleNamespace(is_stopped=lambda: False)
        self.executor = SimpleNamespace(spin_once=Mock(side_effect=self.spin))
        namespace = {
            "time": SimpleNamespace(monotonic=lambda: self.state.now),
            "SETTINGS": {"startup": {"timeout": 5}},
            "omni": SimpleNamespace(usd=SimpleNamespace(get_context=lambda: self.context)),
            "stage": self.stage,
            "timeline": self.timeline,
            "executor": self.executor,
            "app": SimpleNamespace(next_update_async=self.update),
        }
        exec(compile(ast.Module(body=[wait], type_ignores=[]), str(source), "exec"), namespace)
        self.wait_for = namespace["wait_for"]

    def spin(self, timeout_sec):
        if self.state.queued:
            self.state.done = True

    async def update(self):
        self.state.updates += 1
        self.state.now = 100  # First render can block past the service deadline.

    async def test_queued_reply_after_blocked_render_completes(self):
        async def render():
            await self.update()
            self.state.queued = True

        self.wait_for.__globals__["app"].next_update_async = render
        await self.wait_for(lambda: self.state.done, "configure_controller")
        self.assertTrue(self.state.done)
        self.assertEqual(self.state.updates, 1)

    async def test_missing_reply_still_times_out(self):
        with self.assertRaisesRegex(TimeoutError, "configure_controller"):
            await self.wait_for(lambda: self.state.done, "configure_controller")
        self.assertEqual(self.state.updates, 1)

    async def test_scene_change_still_interrupts(self):
        self.context.get_stage = lambda: object()
        with self.assertRaisesRegex(RuntimeError, "startup interrupted"):
            await self.wait_for(lambda: False, "configure_controller")
        self.executor.spin_once.assert_not_called()

    async def test_stopped_timeline_still_interrupts(self):
        self.timeline.is_stopped = lambda: True
        with self.assertRaisesRegex(RuntimeError, "startup interrupted"):
            await self.wait_for(lambda: False, "configure_controller")
        self.executor.spin_once.assert_not_called()


if __name__ == "__main__":
    unittest.main()
