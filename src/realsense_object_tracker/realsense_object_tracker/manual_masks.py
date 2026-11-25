"""Shared box selection and model-free foreground tracking for direct RGB-D."""
import cv2
import numpy as np

from .object_config import DEFAULT_OBJECTS


def select_boxes(rgb, window, objects=DEFAULT_OBJECTS):
    """Select each configured object on one frozen RGB frame; C skips an object."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    boxes = []
    for name in objects:
        preview = bgr.copy()
        cv2.putText(preview, f'{name}: draw box, Enter accepts, C skips', (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
        x, y, w, h = cv2.selectROI(window, preview, False, False)
        boxes.append(np.array([x, y, x+w, y+h], dtype=np.float32) if w and h else None)
    return boxes


def _clip_box(box, width, height):
    value = np.asarray(box, dtype=float)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError('Each selection must be a finite XYXY box or None')
    x1, y1, x2, y2 = np.rint(value).astype(int)
    x1, x2 = np.clip([x1, x2], 0, width)
    y1, y2 = np.clip([y1, y2], 0, height)
    return np.array([x1, y1, x2, y2], dtype=float) if x2-x1 >= 3 and y2-y1 >= 3 else None


def _foreground(bgr, box):
    """GrabCut only a small padded crop; never substitute a background-filled box."""
    height, width = bgr.shape[:2]
    result = np.zeros((height, width), dtype=bool)
    x1, y1, x2, y2 = np.asarray(box, dtype=int)
    pad = max(4, int(.1*max(x2-x1, y2-y1)))
    left, top = max(0, x1-pad), max(0, y1-pad)
    right, bottom = min(width, x2+pad), min(height, y2+pad)
    crop = bgr[top:bottom, left:right]
    scale = min(1., 256/max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    labels = np.full(small.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    a, b, c, d = np.rint(np.array([x1-left, y1-top, x2-left, y2-top])*scale).astype(int)
    labels[b:d, a:c] = cv2.GC_PR_FGD
    if not np.any(labels == cv2.GC_BGD):
        return result
    try:
        cv2.grabCut(small, labels, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return result
    foreground = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
    result[top:bottom, left:right] = cv2.resize(foreground, (right-left, bottom-top),
                                             interpolation=cv2.INTER_NEAREST).astype(bool)
    return result


class ManualMasks:
    """CSRT follows each selected object; GrabCut extracts its visible foreground.

    Appearance tracking cannot rediscover an occluded/lost object reliably: redraw
    its box with R. No detector, training weights, Torch or CUDA are involved.
    """
    def __init__(self, objects=DEFAULT_OBJECTS):
        self.objects = tuple(objects)
        self.reset()

    def reset(self):
        self.shape = None
        self.trackers = None
        self.boxes = [None] * len(self.objects)

    def process(self, rgb, boxes):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Manual tracking needs an RGB uint8 image')
        height, width = rgb.shape[:2]
        if self.shape is not None and self.shape != (height, width):
            raise ValueError('Reset manual tracking before changing image dimensions')
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        scale = min(1., 640/width)
        image = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self.trackers is None:
            if boxes is None or len(boxes) != len(self.objects):
                raise ValueError('Select one box per configured object; use None to skip')
            self.shape = (height, width)
            self.trackers = [None] * len(self.objects)
            for i, box in enumerate(boxes):
                if box is None:
                    continue
                box = _clip_box(box, width, height)
                if box is None:
                    continue
                x1, y1, x2, y2 = np.rint(box*scale).astype(int)
                if x2-x1 < 3 or y2-y1 < 3:
                    continue
                tracker = cv2.TrackerCSRT_create()
                tracker.init(image, (int(x1), int(y1), int(x2-x1), int(y2-y1)))
                self.trackers[i], self.boxes[i] = tracker, box
        else:
            for i, tracker in enumerate(self.trackers):
                if tracker is None:
                    continue
                ok, (x, y, w, h) = tracker.update(image)
                box = _clip_box(np.array([x, y, x+w, y+h])/scale, width, height) if ok else None
                self.boxes[i] = box
                if box is None:
                    self.trackers[i] = None
        masks = np.zeros((len(self.objects), height, width), dtype=bool)
        for i, box in enumerate(self.boxes):
            if box is not None:
                masks[i] = _foreground(bgr, box)
        return masks
