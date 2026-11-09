#!/usr/bin/env python3
"""Prepare an offline YOLOE exemplar checkpoint; inference searches the whole image.

Requires the already-installed .venv_yolo. The box is a visual example in the
reference image, not an inference ROI. Never calls a robot controller.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import cv2
import numpy as np
from ultralytics import YOLO, YOLOE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, action='append', required=True,
                        help='Repeat for representative lighting/views of the same object')
    parser.add_argument('--box', nargs=4, type=float, required=True, metavar=('X1', 'Y1', 'X2', 'Y2'))
    parser.add_argument('--workspace', type=Path, default=Path.home()/'ros2_ws')
    args = parser.parse_args()
    directory = args.workspace/'models'
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory/'yoloe-26n-seg.pt'
    url = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26n-seg.pt'
    expected = '1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b'
    if not checkpoint.is_file():
        urllib.request.urlretrieve(url, checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Official YOLOE checkpoint checksum does not match pinned release')
    import torch
    references = []
    embeddings = []
    model = None
    for reference in args.reference:
        image = cv2.imread(str(reference))
        if image is None:
            raise ValueError('Cannot read reference image: '+str(reference))
        x1, y1, x2, y2 = args.box
        if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
            raise ValueError('Reference box is outside the image')
        # Each image supplies an independent exemplar; average unit embeddings.
        model = YOLOE(str(checkpoint))
        model.predict(image, refer_image=image,
                      visual_prompts={'bboxes': np.asarray([args.box], np.float32), 'cls': np.array([0])},
                      device='0', quantize=16, retina_masks=True, imgsz=640, verbose=False)
        embeddings.append(model.model.pe.detach().float().clone())
        references.append((reference, image))
    embedding = torch.nn.functional.normalize(torch.stack(embeddings).mean(0), dim=-1)
    model.set_classes(['tea_infuser'], embedding)
    destination = directory/'tea_infuser_yoloe.pt'
    model.save(str(destination))
    model.save_prompt_embeddings(str(directory/'tea_infuser_embeddings.npz'))
    # Verify the actual file loaded by the ROS node, with NO runtime prompt/ROI.
    reloaded = YOLO(str(destination))
    detections = []
    for reference, image in references:
        result = reloaded.predict(image, device='0', quantize=16, retina_masks=True,
                                  imgsz=640, conf=0.4, verbose=False)[0]
        if result.masks is None or len(result.boxes) == 0:
            raise RuntimeError('Saved model could not globally re-detect exemplar: '+str(reference))
        detections.append(dict(reference=str(reference.resolve()), box=args.box,
                               reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                               detections=result.boxes.data.cpu().tolist()))
    metadata = dict(source_url=url, source_sha256=expected,
                    model_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                    method='YOLOE visual exemplar embeddings averaged across lighting; not fine-tuned training',
                    tracked_part='metal basket/body; thin handle excluded',
                    class_names=reloaded.names, global_reference_detections=detections)
    (directory/'tea_infuser_yoloe.source.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
