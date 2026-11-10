"""Real RGB-D retains its acquisition geometry through SAM and async F2G."""
import importlib.util
import io
import json
from contextlib import nullcontext
from concurrent.futures import Future
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


SCRIPTS = Path(__file__).parents[1]/'scripts'
SPEC = importlib.util.spec_from_file_location('realsense_f2g_data', SCRIPTS/'realsense_f2g_data.py')
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)
F2G_SPEC = importlib.util.spec_from_file_location('f2g_contract', SCRIPTS.parents[1]/'F2G/isaac_f2g_live.py')
API = importlib.util.module_from_spec(F2G_SPEC)
F2G_SPEC.loader.exec_module(API)
sys.path.insert(0, str(SCRIPTS))
WORKER_SPEC = importlib.util.spec_from_file_location('real_worker', SCRIPTS/'realsense_f2g.py')
WORKER = importlib.util.module_from_spec(WORKER_SPEC)
WORKER_SPEC.loader.exec_module(WORKER)


def inputs(distortion=None, encoding='16UC1'):
    height, width = 12, 16
    header = SimpleNamespace(frame_id='camera_color_optical_frame',
                             stamp=SimpleNamespace(sec=100, nanosec=12))
    rgb = SimpleNamespace(header=header, height=height, width=width, encoding='bgr8',
                          is_bigendian=0, step=width*3+5)
    rows = np.full((height, rgb.step), 255, np.uint8)
    rows[:, :width*3] = np.tile([30, 20, 10], (height, width))
    rgb.data = rows.tobytes()
    dtype = '>u2' if encoding == '16UC1' else '>f4'
    z = np.full((height, width), 750 if encoding == '16UC1' else .75, dtype=dtype)
    depth = SimpleNamespace(header=header, height=height, width=width, encoding=encoding,
                            is_bigendian=1, step=z.strides[0], data=z.tobytes())
    info = SimpleNamespace(header=header, height=height, width=width,
                           k=[20., 0., 8., 0., 20., 6., 0., 0., 1.],
                           d=distortion or [0.]*5, distortion_model='plumb_bob')
    return rgb, depth, info


@pytest.mark.parametrize('encoding', ['16UC1', '32FC1'])
def test_real_depth_units_endianness_and_padded_rgb(encoding):
    messages = inputs(encoding=encoding)
    transform = np.eye(4); transform[:3, 3] = [.5, -.2, .6]
    frame = DATA.RgbdRectifier().capture(*messages, transform, 42)
    np.testing.assert_array_equal(frame['rgb'][0, 0], [10, 20, 30])
    np.testing.assert_allclose(frame['depth'], .75)
    assert frame['depth'].dtype == np.float32
    assert frame['stamp'] == {'sec': 100, 'nanosec': 12}
    transform[0, 3] = 999
    assert frame['T_world_optical'][0, 3] == .5


def test_rectification_respects_rgb_depth_correspondence_and_invalid_depth():
    rgb, depth, info = inputs([.25, -.05, .001, -.001, 0.])
    height, width = rgb.height, rgb.width
    depth.encoding, depth.is_bigendian, depth.step = '32FC1', 0, width*4
    pixels = np.arange(height*width, dtype=np.float32).reshape(height, width)/100+.2
    pixels[3, 4], pixels[5, 6] = np.nan, -1
    depth.data = pixels.tobytes()
    frame = DATA.RgbdRectifier().capture(rgb, depth, info, np.eye(4), 1)
    maps = cv2.initUndistortRectifyMap(frame['K'], np.array(info.d), np.eye(3),
                                     frame['K'], (width, height), cv2.CV_32FC1)
    pixels[~np.isfinite(pixels) | (pixels <= 0)] = 0
    expected = cv2.remap(pixels, *maps, cv2.INTER_NEAREST)
    np.testing.assert_array_equal(frame['depth'], expected)
    assert np.isfinite(frame['depth']).all()


def test_misaligned_frames_bad_intrinsics_and_nonrigid_pose_are_rejected():
    rgb, depth, info = inputs()
    depth.header = SimpleNamespace(frame_id='depth_optical', stamp=rgb.header.stamp)
    with pytest.raises(ValueError, match='optical frame'):
        DATA.RgbdRectifier().capture(rgb, depth, info, np.eye(4), 1)
    rgb, depth, info = inputs(); info.k[0] = 0
    with pytest.raises(ValueError, match='intrinsics'):
        DATA.RgbdRectifier().capture(rgb, depth, info, np.eye(4), 1)
    transform = np.eye(4); transform[0, 0] = 2
    with pytest.raises(ValueError, match='rigid'):
        DATA.RgbdRectifier().capture(*inputs(), transform, 1)
    rgb, depth, info = inputs(); depth.data = b''
    with pytest.raises(ValueError, match='stored data'):
        DATA.RgbdRectifier().capture(rgb, depth, info, np.eye(4), 1)


def test_batch_uses_exact_matched_capture_and_keeps_canonical_world_pose():
    world_camera = np.eye(4); world_camera[:3, 3] = [.5, -.2, .6]
    frame = DATA.RgbdRectifier().capture(*inputs(), world_camera, 42)
    masks = np.ones((2, 12, 16), dtype=bool); masks[1] = False
    camera_object = np.eye(4); camera_object[:3, 3] = [.02, -.03, .7]
    requests = []

    def request(url, body, timeout):
        with np.load(io.BytesIO(body), allow_pickle=False) as arrays:
            assert arrays['masks'].shape == (1, 12, 16)
            np.testing.assert_array_equal(arrays['rgb'], frame['rgb'])
            np.testing.assert_array_equal(arrays['depth'], frame['depth'])
            assert int(arrays['frame_id']) == 42
        requests.append((url, timeout))
        return dict(ok=True, frame_id=42, inference_ms=25., results=[dict(ok=True, frame_id=42,
            T_cam_obj=camera_object.tolist(), size_m=[.08, .08, .094], inference_ms=25.)])

    api = SimpleNamespace(request_json=request, validate_prediction=API.validate_prediction,
                          pose_preview=API.pose_preview, SERVER_URL=API.SERVER_URL)
    result, preview = DATA.infer_frame(api, frame, masks)
    assert requests == [('http://127.0.0.1:8765/predict_batch', 2.)]
    assert result['frame_id'] == 'world' and result['stamp'] == frame['stamp']
    assert list(result['objects']) == ['tea_cup']
    np.testing.assert_allclose(result['objects']['tea_cup']['T_world_obj'], world_camera @ camera_object)
    assert preview.shape == (12, 16, 3)
    json.dumps(result, allow_nan=False)


def test_missing_depth_skips_http_and_bad_server_response_is_rejected():
    frame = DATA.RgbdRectifier().capture(*inputs(), np.eye(4), 9)
    masks = np.zeros((2, 12, 16), bool)
    api = SimpleNamespace(request_json=lambda *_: pytest.fail('No valid masks must not call server'))
    result, preview = DATA.infer_frame(api, frame, masks)
    assert result['objects'] == {} and preview is None
    masks[0] = True
    api = SimpleNamespace(SERVER_URL=API.SERVER_URL, request_json=lambda *a, **kw:
        dict(ok=True, frame_id=123, results=[]))
    with pytest.raises(ValueError, match='match the captured'):
        DATA.infer_frame(api, frame, masks)
    with pytest.raises(ValueError, match='binary masks'):
        DATA.infer_frame(api, frame, np.full((2, 12, 16), 13, dtype=np.uint8))
    with pytest.raises(ValueError, match='matching the RGB-D'):
        DATA.infer_frame(api, frame, np.zeros((2, 10, 16), dtype=bool))


def polling_node():
    messages, notices = [], []
    logger = SimpleNamespace(info=notices.append, warning=notices.append)
    return SimpleNamespace(future=None, generation=0, calibration_ready=True, last_notice=0.,
        server_ready=False, publisher=SimpleNamespace(publish=lambda msg: messages.append(json.loads(msg.data))),
        get_logger=lambda: logger, messages=messages, notices=notices)


def test_http_wait_is_nonblocking_and_late_server_can_recover():
    node = polling_node()
    node.future = Future()
    started = time.monotonic()
    WORKER.RealSenseF2G.poll_result(node)
    assert time.monotonic()-started < .05
    node.request_metadata = (0, time.monotonic())
    node.future.set_exception(ConnectionError('server not started'))
    WORKER.RealSenseF2G.poll_result(node)
    assert node.future is None and not node.server_ready and not node.messages
    node.future = Future()
    node.future.set_result((dict(objects={'tea_cup': {}}, capture_id=7), np.zeros((2, 2, 3), np.uint8)))
    WORKER.RealSenseF2G.poll_result(node)
    assert node.server_ready and node.messages[-1]['capture_id'] == 7


def test_empty_masks_do_not_claim_server_connected_and_pre_reset_results_are_dropped():
    node = polling_node()
    node.future = Future()
    node.request_metadata = (0, time.monotonic())
    node.future.set_result((dict(objects={}), None))
    WORKER.RealSenseF2G.poll_result(node)
    assert not node.server_ready
    node.messages.clear()
    node.generation = 1  # R/reselection or camera recalibration happened during HTTP.
    node.future = Future()
    node.future.set_result((dict(objects={'tea_cup': {}}, capture_id=6), None))
    WORKER.RealSenseF2G.poll_result(node)
    assert not node.messages and not node.server_ready


def test_window_manager_close_errors_hide_preview_without_stopping_tracking(monkeypatch):
    def already_destroyed(*_):
        raise cv2.error('window already destroyed')

    node = SimpleNamespace(display=True, tracker=object(), future=Future())
    tracker, future = node.tracker, node.future
    monkeypatch.setattr(cv2, 'getWindowProperty', already_destroyed)
    monkeypatch.setattr(cv2, 'destroyWindow', already_destroyed)
    assert WORKER.RealSenseF2G.preview_closed(node)
    WORKER.RealSenseF2G.hide_preview(node)
    assert not node.display
    assert node.tracker is tracker and node.future is future and not future.cancelled()


def test_preview_projects_stable_world_pose_using_matched_capture_and_restores_raw_on_timeout(monkeypatch):
    from geometry_msgs.msg import PoseStamped
    import stable_pose_override

    mono = [5.]
    monkeypatch.setattr(stable_pose_override.time, 'monotonic', lambda: mono[0])
    node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100200000000)),
                           create_subscription=lambda *_: object())
    overrides = stable_pose_override.StablePoseOverrides(node)
    world_camera = np.eye(4); world_camera[:3, 3] = [.5, -.2, .6]
    frame = DATA.RgbdRectifier().capture(*inputs(), world_camera, 42)
    camera_object = np.eye(4); camera_object[:3, 3] = [.02, -.03, .7]
    result = dict(objects=dict(tea_cup=dict(T_cam_obj=camera_object.tolist(),
        T_world_obj=(world_camera @ camera_object).tolist(), size_m=[.08, .09, .1])))
    original = json.dumps(result)
    masks = np.ones((2, 12, 16), dtype=bool)
    projections = []
    def render(rgb, mask, k, transform, size, **_):
        assert rgb is frame['rgb'] and k is frame['K']
        np.testing.assert_array_equal(mask, masks[0])
        projections.append(np.asarray(transform).copy())
        return np.zeros((*rgb.shape[:2], 4), np.uint8)
    api = SimpleNamespace(pose_preview=render)
    message = PoseStamped()
    message.header.frame_id, message.header.stamp.sec = 'world', 100
    message.pose.position.x, message.pose.position.y, message.pose.position.z = .7, -.3, .05
    message.pose.orientation.w = 1.
    overrides.receive(message, 'tea_cup')
    image, active = DATA.display_preview(api, frame, masks, result, overrides, 100.2)
    assert active and image.shape == (12, 16, 3)
    expected = np.eye(4); expected[:3, 3] = [.2, -.1, -.55]
    np.testing.assert_allclose(projections[-1], expected, atol=1e-12)
    mono[0] += .601
    _, active = DATA.display_preview(api, frame, masks, result, overrides, 100.2)
    assert not active
    np.testing.assert_array_equal(projections[-1], camera_object)
    assert json.dumps(result) == original


def test_short_f2g_gap_keeps_matched_localisation_boxes_in_the_rgb_window(monkeypatch):
    from rclpy.time import Time

    rgb, depth, info = inputs()
    rgb.header.stamp = Time(seconds=101.3).to_msg()
    frame = DATA.RgbdRectifier().capture(rgb, depth, info, np.eye(4), 42)
    capture = dict(frame, stamp=dict(sec=100, nanosec=0))
    masks = np.ones((2, 12, 16), dtype=bool)
    result = dict(objects={})
    node = SimpleNamespace(poll_result=lambda: None, pending=(rgb, depth, info), calibration_ready=True,
        get_clock=lambda: SimpleNamespace(now=lambda: Time.from_msg(rgb.header.stamp)),
        buffer=SimpleNamespace(lookup_transform=lambda *_: SimpleNamespace(transform=SimpleNamespace(
            translation=SimpleNamespace(x=0., y=0., z=0.), rotation=SimpleNamespace(x=0., y=0., z=0., w=1.)))),
        sequence=0, rectifier=SimpleNamespace(capture=lambda *_: frame), shape=frame['rgb'].shape,
        boxes=[np.zeros(4), np.zeros(4)], torch=SimpleNamespace(autocast=lambda *_, **__: nullcontext(), bfloat16=None),
        tracker=SimpleNamespace(process=lambda *_: masks), publish_surfaces=lambda *_: None,
        future=Future(), last_request=5., request_interval=.2, display=True, last_preview_time=5.,
        preview_context=(result, capture, masks), api=object(), overrides=object(), server_ready=True)
    projected, shown = [], []
    def preview(*args):
        projected.append(args)
        return np.zeros((12, 16, 3), np.uint8), True
    monkeypatch.setattr(WORKER, 'display_preview', preview)
    monkeypatch.setattr(WORKER.time, 'monotonic', lambda: 6.3)
    monkeypatch.setattr(cv2, 'putText', lambda image, label, *_: shown.append(label))
    monkeypatch.setattr(cv2, 'imshow', lambda *_: None)
    WORKER.RealSenseF2G.process(node)
    assert projected and projected[0][1] is capture
    assert shown[-1].startswith('Localisation poses')
    # A fully stale capture still disappears rather than displaying it forever.
    node.pending = (rgb, depth, info)
    monkeypatch.setattr(WORKER.time, 'monotonic', lambda: 7.1)
    WORKER.RealSenseF2G.process(node)
    assert len(projected) == 1
    assert shown[-1].startswith('F2G raw poses')


def test_rgb_missing_object_uses_current_capture_camera_with_stable_cached_geometry(monkeypatch):
    from geometry_msgs.msg import PoseStamped
    import stable_pose_override

    mono = [5.]
    monkeypatch.setattr(stable_pose_override.time, 'monotonic', lambda: mono[0])
    node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100200000000)),
                           create_subscription=lambda *_: object())
    overrides = stable_pose_override.StablePoseOverrides(node)
    camera = np.eye(4); camera[:3, 3] = [.5, -.2, .6]
    frame = DATA.RgbdRectifier().capture(*inputs(), camera, 42)
    masks = np.zeros((2, 12, 16), dtype=bool)
    raw_camera = np.eye(4); raw_camera[2, 3] = .7
    result = dict(objects=dict(tea_cup=dict(T_cam_obj=raw_camera.tolist(),
        T_world_obj=(camera @ raw_camera).tolist(), size_m=[.08, .09, .1])))
    matrices = []
    def render(rgb, mask, k, matrix, size, **_):
        matrices.append(np.asarray(matrix).copy())
        return np.zeros((*rgb.shape[:2], 4), np.uint8)
    api = SimpleNamespace(pose_preview=render)
    DATA.display_preview(api, frame, masks, result, overrides, 100.2)
    stable = PoseStamped()
    stable.header.frame_id, stable.header.stamp.sec = 'world', 100
    stable.pose.position.x, stable.pose.position.y, stable.pose.position.z = .7, -.3, .05
    stable.pose.orientation.w = 1.
    overrides.receive(stable, 'tea_cup')
    current = dict(frame, T_world_optical=camera.copy())
    current['T_world_optical'][0, 3] += .1
    empty = dict(objects={})
    image, active = DATA.display_preview(api, current, masks, empty, overrides, 100.2)
    assert image is not None and active
    np.testing.assert_allclose(matrices[-1][:3, 3], [.1, -.1, -.55], atol=1e-12)
    mono[0] += .601
    image, active = DATA.display_preview(api, current, masks, empty, overrides, 100.2)
    assert image is None and not active
    overrides.receive(stable, 'tea_cup')
    stable.pose.position.z = float('nan')
    overrides.receive(stable, 'tea_cup')
    assert DATA.display_preview(api, current, masks, empty, overrides, 100.2) == (None, False)
    assert empty == dict(objects={}) and len(result['objects']) == 1
