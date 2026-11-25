"""One persistent camera calibration shared by every real-camera launch."""
import json
import os
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_share_directory


def calibration_file():
    path = Path.home() / '.config/AssistWare/realsense_extrinsics.json'
    if not path.exists():
        source = Path(get_package_share_directory('realsense_Extrinsics_calibraion')) / 'config/board_reference.json'
        save_reference(path, json.loads(source.read_text()))
    return path


def save_reference(path, reference):
    """Replace only a complete JSON file; an interrupted write keeps the previous pose."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(reference, indent=2) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
