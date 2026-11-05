"""Small batched adapter for the unchanged, installed F2G-Pose estimator.

Uses the repository's evaluation path: unchanged per-mask preprocessing,
stacked observations, pose-only inference, and FP32 decoding after autocast.
RGB/depth/intrinsics and the existing model/checkpoint are shared. No weights,
global backend flags, or installed environment files are modified here.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import numpy as np


@contextmanager
def _radio_autocast(radio, device_type, dtype):
    """Temporarily mix only RADIO; called while holding the estimator lock."""
    import torch

    original = radio.forward_intermediates
    had_override = "forward_intermediates" in radio.__dict__
    original_override = radio.__dict__.get("forward_intermediates")

    def float_outputs(value):
        if isinstance(value, torch.Tensor):
            return value.float() if value.is_floating_point() else value
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*(float_outputs(item) for item in value))
        if isinstance(value, (tuple, list)):
            return type(value)(float_outputs(item) for item in value)
        if isinstance(value, dict):
            return {key: float_outputs(item) for key, item in value.items()}
        return value

    def forward(*args, **kwargs):
        with torch.autocast(device_type, dtype=dtype):
            result = original(*args, **kwargs)
        return float_outputs(result)

    radio.forward_intermediates = forward
    try:
        yield
    finally:
        if had_override:
            radio.forward_intermediates = original_override
        else:
            del radio.forward_intermediates


def decode_batch(outputs, centers):
    """Decode every item with F2G's original 6D rotation and metric centering."""
    from f2g_pose.geometry import compute_rotation_matrix_from_ortho6d

    centers = np.asarray(centers, dtype=np.float32)
    # BF16 tensors cannot be converted directly to NumPy; geometry also needs
    # FP32 orthogonalization, as in the repository's historical evaluation.
    rotation = compute_rotation_matrix_from_ortho6d(outputs[2].float()).cpu().numpy()
    translation = outputs[3].float().cpu().numpy() + centers
    size = outputs[4].float().cpu().numpy()
    count = len(centers)
    if (rotation.shape != (count, 3, 3) or translation.shape != (count, 3)
            or size.shape != (count, 3)
            or not all(np.isfinite(value).all() for value in (rotation, translation, size))):
        raise RuntimeError("Model produced invalid batched pose or dimensions.")
    transforms = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    transforms[:, :3, :3], transforms[:, :3, 3] = rotation, translation
    return [dict(T_cam_obj=transforms[index], rotation=rotation[index],
                 translation_m=translation[index], size_m=size[index],
                 coordinate_frame="camera: x right, y down, z forward",
                 shape_frame="camera", observed_center_m=centers[index])
            for index in range(count)]


def predict_batch(estimator, rgb, depth, K, masks, *, depth_scale=1.0, precision="bf16",
                  preprocess_workers=1):
    """Return 1–3 independent poses from one shared capture in one model call.

    ``estimator`` is the already loaded PoseEstimator. FP32 inputs preserve
    PointNet CUDA kernel compatibility; autocast only selects eligible model
    operations. The caller measures this complete function for request timing.
    """
    import torch

    if precision not in ("fp32", "bf16", "fp16", "radio_bf16", "radio_fp16"):
        raise ValueError("Unsupported inference precision.")
    if preprocess_workers not in (1, 2, 3):
        raise ValueError("preprocess_workers must be one, two, or three.")
    masks = tuple(masks)
    if not 1 <= len(masks) <= 3:
        raise ValueError("A batch requires one to three object masks.")
    def preprocess(mask):
        return estimator.preprocess(rgb, depth, K, mask, depth_scale)

    if preprocess_workers > 1 and len(masks) > 1:
        with ThreadPoolExecutor(max_workers=preprocess_workers) as pool:
            observations = list(pool.map(preprocess, masks))
    else:
        observations = [preprocess(mask) for mask in masks]
    device = torch.device(estimator.device)
    tensors = [torch.from_numpy(np.stack([getattr(item, key) for item in observations])).to(device)
               for key in ("points", "rgb", "rows", "columns")]
    radio_only = precision.startswith("radio_")
    dtype = torch.bfloat16 if precision.endswith("bf16") else torch.float16
    cuda_context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with estimator.lock, cuda_context, torch.inference_mode():
        estimator.model.eval()
        estimator.model.base_model.radio_encoder.eval()
        radio_context = (_radio_autocast(estimator.model.base_model.radio_encoder, device.type, dtype)
                         if radio_only else nullcontext())
        with radio_context, torch.autocast(device.type, dtype=dtype,
                                           enabled=precision != "fp32" and not radio_only):
            outputs = estimator.model(*tensors, return_shape=False)
        return decode_batch(outputs, np.stack([item.center for item in observations]))
