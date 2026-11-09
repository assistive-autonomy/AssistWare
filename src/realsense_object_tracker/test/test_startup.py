"""Validate launch inputs before GPU/RViz startup, including copied examples."""
from pathlib import Path

import pytest
import yaml

from realsense_object_tracker.model_config import validate_model_path


def test_existing_cup_weights_resolve(tmp_path, monkeypatch):
    weights = tmp_path / 'cup.pt'
    weights.touch()
    monkeypatch.chdir(tmp_path)
    assert validate_model_path('tea_cup', 'cup.pt', '') == weights.resolve()


def test_existing_infuser_weights(tmp_path):
    weights = tmp_path / 'best.pt'
    weights.touch()
    assert validate_model_path('tea_infuser', '', str(weights)) == weights.resolve()


def test_invalid_target_rejected(tmp_path):
    weights = tmp_path / 'model.pt'
    weights.touch()
    with pytest.raises(ValueError):
        validate_model_path('other', str(weights), str(weights))


def test_infuser_needs_trained_weights():
    with pytest.raises(ValueError, match='trained'):
        validate_model_path('tea_infuser', '', '')


def test_copied_placeholder_explained():
    with pytest.raises(ValueError, match='placeholder'):
        validate_model_path('tea_infuser', '', '/absolute/path/best.pt')


def test_missing_model_explained(tmp_path):
    with pytest.raises(ValueError, match='does not exist'):
        validate_model_path('tea_cup', str(tmp_path / 'missing.pt'), '')


def test_rviz_marker_uses_jazzy_topic_property():
    config = Path(__file__).resolve().parents[1] / 'rviz' / 'tracking.rviz'
    displays = yaml.safe_load(config.read_text())['Visualization Manager']['Displays']
    markers = [display for display in displays if display['Class'] == 'rviz_default_plugins/Marker']
    assert {marker['Topic']['Value'] for marker in markers} >= {
        '/object_tracker/tea_cup/centre_marker', '/object_tracker/tea_infuser/centre_marker'}
    assert all('Marker Topic' not in marker for marker in markers)
