"""Add the optional F2G client to the existing FR3 process without changing it."""

from pathlib import Path
import runpy
import sys


def main():
    fr3_main = runpy.run_path(sys.argv.pop(1))["main"]
    runtime = fr3_main.__globals__
    attach = runtime["_attach_async"]
    stop = runtime["_stop_controller"]
    client = None

    async def attach_with_f2g(*args, **kwargs):
        nonlocal client
        await attach(*args, **kwargs)
        if client is None:
            launch = runpy.run_path(str(Path(__file__).with_name("isaac_f2g_live.py")))["launch"]
            client = launch(both_cameras=True)

    def stop_with_f2g(*args, **kwargs):
        try:
            if client is not None:
                client.close()
        except Exception as error:
            print(f"[F2G] Client cleanup failed: {error}", file=sys.stderr, flush=True)
        finally:
            stop(*args, **kwargs)

    runtime["_attach_async"] = attach_with_f2g
    runtime["_stop_controller"] = stop_with_f2g
    return fr3_main()


if __name__ == "__main__":
    raise SystemExit(main())
