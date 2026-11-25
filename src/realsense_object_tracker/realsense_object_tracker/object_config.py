"""One ordered list of real-camera objects shared by all tracking backends."""
import colorsys
from pathlib import Path
import re

import yaml


DEFAULT_OBJECTS = ('tea_cup', 'tea_infuser')


def default_objects_file():
    from ament_index_python.packages import get_package_share_directory

    return str(Path(get_package_share_directory('realsense_object_tracker')) / 'config/objects.yaml')


def load_objects(path=None):
    source = Path(path or default_objects_file()).expanduser()
    data = yaml.safe_load(source.read_text())
    objects = data.get('objects') if isinstance(data, dict) else None
    if (not isinstance(objects, list) or not objects
            or any(not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name)
                   for name in objects)
            or len(set(objects)) != len(objects)):
        raise ValueError(f'{source}: objects must be a nonempty list of unique names using a-z, 0-9 and underscores')
    return tuple(objects)


def colors_for(objects):
    """Deterministic OpenCV BGR colours; retain the existing cup and infuser colours."""
    known = {'tea_cup': (40, 180, 255), 'tea_infuser': (255, 220, 40)}
    colors = []
    for index, name in enumerate(objects):
        rgb = colorsys.hsv_to_rgb((index * .61803398875 + .33) % 1., .75, 1.)
        colors.append(known.get(name, tuple(round(channel * 255) for channel in rgb[::-1])))
    return tuple(colors)
