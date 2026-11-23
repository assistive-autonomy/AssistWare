#!/usr/bin/env python3
"""Extend the existing FR3 process, using the same hook pattern as F2G."""
from pathlib import Path
import os
import runpy
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from follow_target import TargetFollower


def main():
    fr3_script = sys.argv.pop(1)
    fr3_main = runpy.run_path(fr3_script)["main"]
    runtime = fr3_main.__globals__
    attach, stop = runtime["_attach_async"], runtime["_stop_controller"]
    publisher = runtime["ScenePosePublisher"]
    follower = None

    async def attach_with_target(*args, **kwargs):
        nonlocal follower
        if follower is not None:
            follower.close()
            follower = None
        await attach(*args, **kwargs)
        # Reuse the existing measured joint/gripper move, not another controller.
        # The saved nearly-straight pose offers little Cartesian workspace.
        import omni.kit.app
        import omni.timeline
        import omni.usd
        print("TARGET FOLLOWING: moving to the existing home pose and opening fingers...", flush=True)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, sys.path)))
        process = subprocess.Popen([
            sys.executable, fr3_script, "move", "0", "-.7854", "0", "-2.3562", "0", "1.5708", ".7854",
            "--controller", "position", "--seconds", "3", "--gripper", "open"], env=env)
        try:
            deadline = time.monotonic()+120
            while process.poll() is None:
                if (time.monotonic()>deadline or not omni.timeline.get_timeline_interface().is_playing()
                        or omni.usd.get_context().get_stage() != args[1]):
                    raise RuntimeError("Target-following homing timed out or was interrupted")
                await omni.kit.app.get_app().next_update_async()
            if process.returncode:
                raise RuntimeError("The existing FR3 home command failed; see its error above")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        follower = TargetFollower(runtime, args[1])

    class SceneWithTarget(publisher):
        def on_update(self, *args):
            super().on_update(*args)
            if follower is not None:
                follower.update()

    def stop_with_target(*args, **kwargs):
        nonlocal follower
        try:
            if follower is not None:
                follower.close()
                follower = None
        finally:
            stop(*args, **kwargs)

    runtime.update(_attach_async=attach_with_target, _stop_controller=stop_with_target,
                   ScenePosePublisher=SceneWithTarget)
    return fr3_main()


if __name__ == "__main__":
    raise SystemExit(main())
