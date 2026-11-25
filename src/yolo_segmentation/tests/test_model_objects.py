"""Visual-prompt identities remain aligned for arbitrary object lists and skips."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


class Tensor:
    def __init__(self, values): self.values = np.asarray(values)
    def int(self): return self
    def cpu(self): return self
    def numpy(self): return self.values
    def __getitem__(self, index): return Tensor(self.values[index])


@pytest.mark.parametrize('count', [1, 3, 10])
def test_visual_prompt_names_skips_native_masks_and_reset(monkeypatch, count):
    names = tuple(f'object_{index}' for index in range(count))
    boxes = [None if index % 4 == 1 else np.array([1, 1, 6, 7]) for index in range(count)]
    selected = [index for index, box in enumerate(boxes) if box is not None]
    embeddings, class_names, calls = Mock(), [], []
    inner = SimpleNamespace(pe=embeddings, names=list(names),
                            set_classes=lambda names, _: class_names.append(names))
    backend = SimpleNamespace(model=inner, names=None)
    model = SimpleNamespace(model=inner, predictor=SimpleNamespace(model=backend))
    expected = np.zeros((count, 12, 14), dtype=bool)
    for index in selected:
        expected[index, index:index+2, 3:9] = True
    def predict(bgr, **kwargs):
        calls.append(kwargs)
        if 'visual_prompts' in kwargs:
            return []
        order = list(reversed(range(len(selected))))
        result = SimpleNamespace(
            boxes=SimpleNamespace(cls=Tensor(order), conf=Tensor(np.ones(len(order)))),
            masks=SimpleNamespace(data=Tensor(expected[[selected[index] for index in order]])))
        return [result]
    model.predict = predict
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True), set_num_threads=lambda _: None))
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLOE=lambda _: model))
    monkeypatch.setitem(sys.modules, 'ultralytics.models.yolo.yoloe',
                        SimpleNamespace(YOLOEVPSegPredictor=object))
    path = Path(__file__).parents[1]/'scripts/yolo_model.py'
    spec = importlib.util.spec_from_file_location('yolo_configured_objects', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tracker = module.YoloMasks('/models/yolo.pt', objects=names)
    image = np.zeros((12, 14, 3), dtype=np.uint8)
    tracker.initialize('camera', image, boxes)
    np.testing.assert_array_equal(calls[0]['visual_prompts']['cls'], np.arange(len(selected)))
    masks = tracker.predict('camera', image)
    np.testing.assert_array_equal(masks, expected)
    assert class_names[-1] == [names[index] for index in selected]
    tracker.reset('camera')
    assert not tracker.predict('camera', image).any()
    original = module.YoloMasks('/models/yolo.pt')
    original.initialize('sim_camera', image, [None, None])
    assert original.predict('sim_camera', image).shape == (2, 12, 14)
