"""Create one RViz cloud/centre display for every configured object."""
from pathlib import Path
import tempfile

import yaml

from .object_config import colors_for


def build_tracking_rviz(objects, template=None):
    if template is None:
        from ament_index_python.packages import get_package_share_directory

        template = Path(get_package_share_directory('realsense_object_tracker')) / 'rviz/tracking.rviz'
    config = yaml.safe_load(Path(template).read_text())
    displays = config['Visualization Manager']['Displays']
    displays[:] = [item for item in displays if item['Class'] not in (
        'rviz_default_plugins/PointCloud2', 'rviz_default_plugins/Marker')]
    for name, bgr in zip(objects, colors_for(objects)):
        def topic(suffix):
            return {'Value': f'/object_tracker/{name}/{suffix}', 'Reliability Policy': 'Reliable',
                    'Durability Policy': 'Volatile', 'History Policy': 'Keep Last', 'Depth': 1}

        displays.extend([
            {'Class': 'rviz_default_plugins/PointCloud2', 'Name': name+' surface', 'Enabled': True,
             'Topic': topic('points'), 'Size (m)': .003, 'Style': 'Points',
             'Color Transformer': 'FlatColor', 'Color': '; '.join(map(str, bgr[::-1])), 'Decay Time': 0},
            {'Class': 'rviz_default_plugins/Marker', 'Name': name+' centre (position only)',
             'Enabled': True, 'Topic': topic('centre_marker')},
        ])
    with tempfile.NamedTemporaryFile(mode='w', prefix='assistware-tracking-', suffix='.rviz', delete=False) as output:
        yaml.safe_dump(config, output, sort_keys=False)
        return output.name


def remove_tracking_rviz(context, path):
    Path(path).unlink(missing_ok=True)
    return []
