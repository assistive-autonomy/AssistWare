"""Run in Isaac Sim's Script Editor, or through runpy.run_path()."""
import runpy
from pathlib import Path

# Script Editor may execute an opened file through a temporary script path.
_source = globals().get("__file__")
_candidates = [Path(_source).resolve().with_name("isaac_f2g_live.py")] if _source else []
_candidates.append(Path.home() / "AssistWare/src/F2G/isaac_f2g_live.py")
_client = next((path for path in _candidates if path.is_file()), None)
if _client is None:
    raise FileNotFoundError("Run the isaac_f2g_live.py file in your workspace's F2G folder.")
runpy.run_path(str(_client), run_name="__main__")
