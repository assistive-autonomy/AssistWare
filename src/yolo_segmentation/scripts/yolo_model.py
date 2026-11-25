"""Two-camera visual prompts with one shared YOLOE segmentation model."""
import numpy as np
import torch
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor


OBJECTS = ('tea_cup', 'tea_infuser')


class YoloMasks:
    def __init__(self, model_path, image_size=640, confidence=0.20, objects=OBJECTS):
        if not torch.cuda.is_available():
            raise RuntimeError('YOLO segmentation needs CUDA.')
        if image_size <= 0 or not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Use a positive image size and confidence between zero and one.')
        torch.set_num_threads(4)
        self.objects = tuple(objects)
        if not self.objects or len(set(self.objects)) != len(self.objects):
            raise ValueError('Provide a nonempty list of unique object names.')
        self.model = YOLOE(str(model_path))
        self.options = dict(imgsz=int(image_size), conf=float(confidence), device=0,
                            quantize=16, retina_masks=True, verbose=False, save=False)
        self.profiles = {}

    def initialize(self, camera, bgr, boxes):
        """Cache reference appearance once; one XYXY box or None per object."""
        if len(boxes) != len(self.objects):
            raise ValueError('Provide one box per object, using None for a skipped object.')
        selected = [i for i, box in enumerate(boxes) if box is not None]
        if not selected:
            self.profiles[camera] = (None, [])
            return
        prompts = dict(bboxes=np.asarray([boxes[i] for i in selected], dtype=np.float32),
                       cls=np.arange(len(selected), dtype=np.int32))
        self.model.predict(bgr, refer_image=bgr, visual_prompts=prompts,
                           predictor=YOLOEVPSegPredictor, **self.options)
        self.profiles[camera] = (self.model.model.pe.detach().clone(), selected)

    def predict(self, camera, bgr):
        """Return native-size masks, with zeros for missing/skipped objects."""
        masks = np.zeros((len(self.objects), *bgr.shape[:2]), dtype=bool)
        embedding, selected = self.profiles.get(camera, (None, []))
        if not selected:
            return masks
        names = [self.objects[i] for i in selected]
        # The public setter rebuilds the predictor; refresh both model copies.
        self.model.model.set_classes(names, embedding)
        if self.model.predictor is not None:
            backend = self.model.predictor.model
            backend.model.set_classes(names, embedding)
            backend.names = backend.model.names
        result = self.model.predict(bgr, **self.options)[0]
        if result.masks is None or result.boxes is None:
            return masks
        classes = result.boxes.cls.int().cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        for local_id, object_id in enumerate(selected):
            matches = np.flatnonzero(classes == local_id)
            if len(matches):
                best = matches[np.argmax(scores[matches])]
                mask = result.masks.data[int(best)].cpu().numpy()
                if mask.shape != bgr.shape[:2]:
                    raise RuntimeError('YOLO returned a mask that is not aligned with the camera image.')
                masks[object_id] = mask.astype(bool)
        return masks

    def reset(self, camera=None):
        if camera is None:
            self.profiles.clear()
        else:
            self.profiles.pop(camera, None)
