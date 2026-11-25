"""Selections follow image motion, exclude background, and stop on tracking loss."""
import cv2
import numpy as np
import pytest

from realsense_object_tracker import manual_masks as module


def scene(dx=0):
    rgb = np.full((200, 280, 3), (40, 100, 60), dtype=np.uint8)
    rgb[50:140, 60+dx:125+dx] = (205, 65, 45)
    for x, y in [(72, 65), (103, 80), (83, 110), (111, 125)]:
        cv2.circle(rgb, (x+dx, y), 4, (220, 180, 40), -1)
    return rgb


def test_manual_selector_preserves_frozen_frame_and_rgb_colour(monkeypatch):
    rgb = scene()
    original = rgb.copy()
    shown = []
    def select(window, preview, *_):
        shown.append((window, preview.copy()))
        return (60, 50, 65, 90) if len(shown) == 1 else (0, 0, 0, 0)
    monkeypatch.setattr(cv2, 'selectROI', select)
    boxes = module.select_boxes(rgb, 'RealSense')
    np.testing.assert_array_equal(boxes[0], [60, 50, 125, 140])
    assert boxes[1] is None
    np.testing.assert_array_equal(rgb, original)
    np.testing.assert_array_equal(shown[0][1][100, 100], rgb[100, 100, ::-1])
    np.testing.assert_array_equal(shown[0][1][50:], shown[1][1][50:])


def test_tracks_translating_foreground_without_model_weights():
    tracker = module.ManualMasks()
    boxes = [np.array([54, 44, 131, 146]), None]
    initial = tracker.process(scene(), boxes)
    assert initial.dtype == bool and initial.shape == (2, 200, 280)
    assert not initial[1].any()
    y, x = np.nonzero(initial[0])
    assert len(x) > 4000
    assert x.min() >= 59 and x.max() <= 125
    for dx in [4, 8, 12, 16, 20]:
        masks = tracker.process(scene(dx), boxes)
    y, x = np.nonzero(masks[0])
    assert len(x) > 3500
    assert abs(np.median(x)-112) < 4
    assert not masks[0][:40].any()
    assert not masks[0][150:].any()


def test_tracking_loss_clears_roi_until_explicit_reset(monkeypatch):
    class Lost:
        def init(self, *_): pass
        def update(self, *_): return False, (0, 0, 0, 0)
    monkeypatch.setattr(cv2, 'TrackerCSRT_create', Lost)
    tracker = module.ManualMasks()
    boxes = [np.array([54, 44, 131, 146]), None]
    assert tracker.process(scene(), boxes)[0].any()
    assert not tracker.process(scene(20), boxes).any()
    assert not tracker.process(scene(), boxes).any()
    assert tracker.boxes == [None, None]
    tracker.reset()
    assert tracker.process(scene(), boxes)[0].any()


def test_resolution_change_requires_new_selection_and_all_skips_work():
    tracker = module.ManualMasks()
    assert not tracker.process(scene(), [None, None]).any()
    with pytest.raises(ValueError, match='Reset'):
        tracker.process(np.zeros((100, 100, 3), np.uint8), [None, None])
    tracker.reset()
    assert tracker.process(np.zeros((100, 100, 3), np.uint8), [None, None]).shape == (2, 100, 100)


def test_failed_segmentation_does_not_fall_back_to_rectangular_background(monkeypatch):
    def fail(*_): raise cv2.error('cannot segment')
    monkeypatch.setattr(cv2, 'grabCut', fail)
    assert not module.ManualMasks().process(scene(), [[54, 44, 131, 146], None]).any()


@pytest.mark.parametrize('count', [1, 3, 10])
def test_one_prompt_and_mask_slot_per_configured_object_in_order(monkeypatch, count):
    objects = tuple('object_'+str(i) for i in range(count))
    labels, prompts = [], []
    monkeypatch.setattr(cv2, 'putText', lambda image, label, *_: labels.append(label))
    monkeypatch.setattr(cv2, 'selectROI', lambda window, image, *_: prompts.append(window) or (0, 0, 0, 0))
    boxes = module.select_boxes(scene(), 'RealSense', objects)
    assert boxes == [None]*count
    assert len(prompts) == count
    assert [label.split(':')[0] for label in labels] == list(objects)
    tracker = module.ManualMasks(objects)
    assert tracker.process(scene(), boxes).shape == (count, 200, 280)
    tracker.reset()
    assert len(tracker.boxes) == count
