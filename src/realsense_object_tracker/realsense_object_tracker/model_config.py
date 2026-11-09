"""Cheap startup checks shared by the launch file and CUDA node."""
from pathlib import Path


def validate_model_path(target, cup_weights, infuser_weights):
    if target not in ('tea_cup', 'tea_infuser'):
        raise ValueError('target must be tea_cup or tea_infuser')
    value = cup_weights if target == 'tea_cup' else infuser_weights
    if not value:
        raise ValueError(
            'tea_infuser needs local segmentation weights (a trained model or prepared YOLOE exemplar); none were supplied. '
            'The COCO model has no tea-infuser class. Use target:=tea_cup with a cup, '
            'or run scripts/prepare_infuser.py and pass the resulting real checkpoint path.'
            if target == 'tea_infuser' else 'cup_weights must point to your local YOLO segmentation model.')
    if str(value).startswith('/absolute/path/'):
        raise ValueError(
            f'{value!r} is an example placeholder, not a supplied model. '
            'tea_infuser needs a real custom or prepared YOLOE infuser checkpoint. '
            'For the installed COCO model, run target:=tea_cup with no infuser_weights argument.')
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'Model file does not exist: {path}. Supply a real local segmentation weights file.')
    return path
