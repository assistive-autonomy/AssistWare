"""Exercise optional-client lifecycle against real runpy-loaded scripts."""

import builtins
from contextlib import contextmanager
import io
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


wrapper = runpy.run_path(str(Path(__file__).resolve().parents[1] / "run_fr3_f2g.py"))


class LifecycleTests(unittest.TestCase):
    @contextmanager
    def runtime(self, *, attachments=1, attach_fails=False, close_fails=False):
        events = []
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fr3 = directory / "fr3_node.py"
            fr3.write_text(f'''
import asyncio
import builtins
import sys
events = builtins._f2g_lifecycle_events

async def _attach_async(robot_path, stage):
    events.append(("attach-start", robot_path, stage))
    await asyncio.sleep(0)
    if {attach_fails!r}:
        raise RuntimeError("controller startup failed")
    events.append("attach-ready")

def _stop_controller(*, stage, robot_path):
    events.append(("controller-stop", robot_path, stage))

def main():
    try:
        for _ in range({attachments}):
            asyncio.run(_attach_async("robot", stage="scene"))
        return 23, sys.argv[1:]
    finally:
        _stop_controller(stage="scene", robot_path="robot")
''')
            (directory / "isaac_f2g_live.py").write_text(f'''
import builtins
events = builtins._f2g_lifecycle_events
events.append("client-module-load")

class Client:
    def close(self):
        events.append("client-close")
        if {close_fails!r}:
            raise RuntimeError("client cleanup failed")

def launch(*, both_cameras=False):
    assert both_cameras
    events.append("client-launch")
    return Client()
''')
            main = wrapper["main"]
            with patch.object(builtins, "_f2g_lifecycle_events", events, create=True), \
                    patch.object(sys, "argv", ["run_fr3_f2g.py", str(fr3), "bringup", "--headless"]), \
                    patch.dict(main.__globals__, {"__file__": str(directory / "run_fr3_f2g.py")}):
                yield main, events

    def test_launch_follows_successful_attach_and_preserves_main_result_and_arguments(self):
        with self.runtime() as (main, events):
            self.assertEqual(main(), (23, ["bringup", "--headless"]))
            self.assertEqual(events, [
                ("attach-start", "robot", "scene"), "attach-ready",
                "client-module-load", "client-launch", "client-close",
                ("controller-stop", "robot", "scene"),
            ])

    def test_reattach_reuses_one_client(self):
        with self.runtime(attachments=2) as (main, events):
            main()
            self.assertEqual(events.count("attach-ready"), 2)
            self.assertEqual(events.count("client-launch"), 1)
            self.assertEqual(events.count("client-module-load"), 1)
            self.assertEqual(events.count("client-close"), 1)

    def test_failed_client_close_still_stops_controller_afterwards(self):
        with self.runtime(close_fails=True) as (main, events):
            with patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(main(), (23, ["bringup", "--headless"]))
            self.assertIn("[F2G] Client cleanup failed: client cleanup failed", stderr.getvalue())
            self.assertEqual(events[-2:], ["client-close", ("controller-stop", "robot", "scene")])

    def test_failed_controller_startup_never_loads_or_starts_client(self):
        with self.runtime(attach_fails=True) as (main, events):
            with self.assertRaisesRegex(RuntimeError, "controller startup failed"):
                main()
            self.assertEqual(events, [
                ("attach-start", "robot", "scene"), ("controller-stop", "robot", "scene"),
            ])


if __name__ == "__main__":
    unittest.main()
