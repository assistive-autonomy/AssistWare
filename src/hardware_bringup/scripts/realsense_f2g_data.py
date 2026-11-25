"""Matched real RGB-D snapshots and the existing local F2G batch contract."""
import io

import cv2
import numpy as np
from realsense_object_tracker.object_config import DEFAULT_OBJECTS, colors_for


OBJECTS = DEFAULT_OBJECTS
BATCH_SIZE = 3  # The existing F2G server's bounded GPU batch size.


def display_preview(api, frame, masks, result, overrides, now_s, objects=OBJECTS, colors=None):
    """Project optional world-pose overrides onto the original captured RGB."""
    preview, stable = None, False
    world_camera = np.linalg.inv(frame['T_world_optical'])
    capture_s = frame['stamp']['sec']+frame['stamp']['nanosec']/1e9
    colors = colors_for(objects) if colors is None else colors
    for index, name in enumerate(objects):
        prediction = result['objects'].get(name)
        if prediction is None:
            selected = overrides.select_missing(name, now_s)
            if selected is None:
                continue
            matrix, size, active = selected
            camera_object = world_camera @ matrix
        else:
            matrix, size, active = overrides.select(name, np.asarray(prediction['T_world_obj']),
                                                    prediction['size_m'], now_s, capture_s)
            camera_object = world_camera @ matrix if active else np.asarray(prediction['T_cam_obj'])
        preview = api.pose_preview(frame['rgb'], masks[index], frame['K'], camera_object, size,
                                   rgba=preview, box_color=colors[index][::-1])
        stable |= active
    return (cv2.cvtColor(preview, cv2.COLOR_RGBA2BGR) if preview is not None else None), stable


def image_array(message, dtype, channels=1):
    dtype = np.dtype(dtype).newbyteorder('>' if message.is_bigendian else '<')
    minimum = message.width * channels * dtype.itemsize
    if message.height < 1 or message.width < 1 or message.step < minimum or len(message.data) != message.height * message.step:
        raise ValueError('Image dimensions, row stride and stored data disagree')
    shape = (message.height, message.width, channels) if channels > 1 else (message.height, message.width)
    strides = (message.step, dtype.itemsize*channels, dtype.itemsize) if channels > 1 else (message.step, dtype.itemsize)
    return np.ndarray(shape, dtype=dtype, buffer=message.data, strides=strides)


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5)):
        raise ValueError('Camera transform must be a finite rigid pose')
    return matrix.copy()


def transform_matrix(transform):
    t, q = transform.translation, transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    if not np.isfinite([x, y, z, w]).all() or not np.isclose(x*x+y*y+z*z+w*w, 1., atol=1e-4):
        raise ValueError('Invalid optical-frame quaternion')
    matrix = np.eye(4)
    matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    matrix[:3, 3] = [t.x, t.y, t.z]
    return rigid_matrix(matrix)


class RgbdRectifier:
    def __init__(self):
        self.key = self.maps = None

    def capture(self, rgb, depth, info, world_optical, capture_id):
        if rgb.encoding not in ('rgb8', 'bgr8') or depth.encoding not in ('16UC1', '32FC1'):
            raise ValueError('Use RGB8/BGR8 and aligned 16UC1/32FC1 depth')
        if not (rgb.header.frame_id == depth.header.frame_id == info.header.frame_id):
            raise ValueError('Use colour-aligned RGB, depth and CameraInfo in one optical frame')
        if (rgb.height, rgb.width) != (depth.height, depth.width) or (rgb.height, rgb.width) != (info.height, info.width):
            raise ValueError('Aligned RGB, depth and intrinsics must have identical dimensions')
        stamps = [message.header.stamp.sec+message.header.stamp.nanosec*1e-9 for message in (rgb, depth, info)]
        if max(stamps)-min(stamps) > .035:
            raise ValueError('RGB-D acquisition timestamps do not match')
        pixels = image_array(rgb, np.uint8, 3).copy()
        if rgb.encoding == 'bgr8':
            pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        z = image_array(depth, np.uint16 if depth.encoding == '16UC1' else np.float32).astype(np.float32)
        if depth.encoding == '16UC1':
            z *= .001
        z[~np.isfinite(z) | (z <= 0) | (z > 3.)] = 0
        k, distortion = np.asarray(info.k, dtype=np.float64).reshape(3, 3), np.asarray(info.d, dtype=np.float64)
        if (not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                or abs(k[0, 1])+abs(k[1, 0]) > 1e-6 or not np.allclose(k[2], [0, 0, 1])
                or not np.isfinite(distortion).all()):
            raise ValueError('Invalid calibrated pinhole intrinsics')
        if np.any(distortion):
            if info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
                raise ValueError('Unsupported nonzero colour distortion model')
            key = (rgb.width, rgb.height, tuple(k.ravel()), tuple(distortion))
            if key != self.key:
                self.maps = cv2.initUndistortRectifyMap(k, distortion, np.eye(3), k,
                                                     (rgb.width, rgb.height), cv2.CV_32FC1)
                self.key = key
            pixels = cv2.remap(pixels, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            z = cv2.remap(z, *self.maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        return dict(rgb=np.ascontiguousarray(pixels), depth=np.ascontiguousarray(z), K=k.copy(),
                    T_world_optical=rigid_matrix(world_optical), capture_id=int(capture_id),
                    stamp=dict(sec=int(rgb.header.stamp.sec), nanosec=int(rgb.header.stamp.nanosec)))


def infer_frame(api, frame, masks, timeout=2., objects=OBJECTS, colors=None):
    """Infer every selected object in bounded batches from the same RGB-D capture."""
    masks = np.asarray(masks)
    if (masks.shape != (len(objects), *frame['depth'].shape)
            or masks.dtype.kind not in 'bu' or not np.isin(masks, [0, 1, 255]).all()):
        raise ValueError('Segmenter must provide binary masks matching the RGB-D image, one per configured object')
    colors = colors_for(objects) if colors is None else colors
    masks = masks.astype(bool)
    selected = [i for i, mask in enumerate(masks)
                if np.count_nonzero(mask & np.isfinite(frame['depth']) & (frame['depth'] > 0)) >= 50]
    if not selected:
        return dict(frame_id='world', stamp=frame['stamp'], capture_id=frame['capture_id'],
                    objects={}, inference_ms=0.), None
    predictions, preview, inference_ms = {}, None, 0.
    for start in range(0, len(selected), BATCH_SIZE):
        indices = selected[start:start+BATCH_SIZE]
        buffer = io.BytesIO()
        np.savez(buffer, rgb=frame['rgb'], depth=frame['depth'], K=frame['K'],
                 masks=np.ascontiguousarray(masks[indices], dtype=np.uint8),
                 frame_id=np.array(frame['capture_id'], dtype=np.int64))
        result = api.request_json(api.SERVER_URL+'/predict_batch', body=buffer.getvalue(), timeout=timeout)
        if (not result.get('ok') or result.get('frame_id') != frame['capture_id']
                or len(result.get('results', [])) != len(indices)):
            raise ValueError('F2G batch response does not match the captured RGB-D frame')
        elapsed = float(result['inference_ms'])
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('F2G returned invalid inference timing')
        inference_ms += elapsed
        for index, prediction in zip(indices, result['results']):
            camera_object, size = api.validate_prediction(prediction, frame['capture_id'])
            predictions[objects[index]] = dict(T_world_obj=(frame['T_world_optical'] @ camera_object).tolist(),
                                             T_cam_obj=camera_object.tolist(), size_m=size.tolist())
            preview = api.pose_preview(frame['rgb'], masks[index], frame['K'], camera_object, size,
                                       rgba=preview, box_color=colors[index][::-1])
    return dict(frame_id='world', stamp=frame['stamp'], capture_id=frame['capture_id'],
                objects=predictions, inference_ms=inference_ms), cv2.cvtColor(preview, cv2.COLOR_RGBA2BGR)
