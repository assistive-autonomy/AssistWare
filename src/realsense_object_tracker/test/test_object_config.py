"""Configured identities determine selection order, topic names and RViz displays."""
from pathlib import Path

import pytest
import yaml

from realsense_object_tracker.object_config import colors_for, load_objects
from realsense_object_tracker.tracking_rviz import build_tracking_rviz, remove_tracking_rviz


@pytest.mark.parametrize('objects', [['apple'], ['tea_cup', 'tea_infuser', 'apple'],
    ['object_'+str(i) for i in range(10)]])
def test_object_order_and_rviz_topics_match_config_without_fixed_count(tmp_path, objects):
    source = tmp_path / 'objects.yaml'
    source.write_text(yaml.safe_dump({'objects': objects}))
    loaded = load_objects(source)
    assert loaded == tuple(objects)
    template = Path(__file__).parents[1] / 'rviz/tracking.rviz'
    output = build_tracking_rviz(loaded, template)
    try:
        config = yaml.safe_load(Path(output).read_text())
        assert config['Visualization Manager']['Global Options']['Fixed Frame'] == 'world'
        displays = config['Visualization Manager']['Displays']
        topics = [display['Topic']['Value'] for display in displays if 'Topic' in display]
        assert topics == [f'/object_tracker/{name}/{suffix}' for name in objects
                          for suffix in ('points', 'centre_marker')]
        assert all('Marker Topic' not in display for display in displays)
    finally:
        remove_tracking_rviz(None, output)
    assert not Path(output).exists()


@pytest.mark.parametrize('value', [None, {}, {'objects': []}, {'objects': 'apple'},
    {'objects': ['apple', 'apple']}, {'objects': ['apple/pose']}, {'objects': [3]},
    {'objects': ['Apple']}, {'objects': ['2apple']}])
def test_invalid_names_cannot_create_ambiguous_or_invalid_ros_topics(tmp_path, value):
    source = tmp_path / 'objects.yaml'
    source.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match='unique names'):
        load_objects(source)


def test_legacy_colors_are_preserved_when_objects_are_reordered():
    assert colors_for(('tea_infuser', 'apple', 'tea_cup'))[::2] == ((255, 220, 40), (40, 180, 255))
    colors = colors_for(tuple('object_'+str(i) for i in range(10)))
    assert len(set(colors)) == 10
    assert all(0 <= channel <= 255 for color in colors for channel in color)
