"""F2G-Pose live client for the FR3 workspace, Isaac Sim 6.1/6.2.

Run this file INSIDE the Isaac Sim Script Editor, while the separate
f2g_pose_server.py process is READY on 127.0.0.1:8765. No pip installation is
needed in Isaac Sim. Estimate all three main objects, or select a single one.

Defaults: /World/Camera, cup/infuser/blue plate together, 640x467, up to 10 groups/s.
The selected segmenter supplies a mask; F2G estimates the canonical object
pose and metric dimensions from RGB and Z-depth. Ground-truth object poses
are never sent to F2G. The preview uses the exact image sent for that result.

Buttons: Start/resume, Pause, Save sample. Closing the window pauses it.
Rerunning this file reuses the existing client and sensor for the same stage.
Camera selector: Camera keeps the original fixed view; Clair uses the attached
D455 colour viewpoint with aligned Z-depth. Its render-time pose supports a
moving wrist. Start/resume resets the fixed Camera reference after moving it.

From the Script Editor, the latest result is available as:
    import builtins
    print(builtins.F2G_LIVE.latest_result)
To release this client's resources:
    builtins.F2G_LIVE.close()

Camera and semantic edits use an owned anonymous session sublayer. Isaac's
native Hydra capture can also create runtime /Render entries in the root
layer. close() explicitly releases this client's render product, removes
only its product references, and removes its session layer. Close the client
before saving the scene to exclude those runtime capture entries. This
client never calls stage Save(), commands the robot, or moves the target.

Coordinate conventions:
T_cam_obj: object -> optical camera (+X right, +Y down, +Z forward), metres.
T_world_obj: object -> USD world, translation in metres. This is the F2G
canonical object frame, which need not equal the USD asset's pivot/frame.

Primary API references (originally checked against Isaac Sim release/6.1 source;
capture, camera switching and inference also verified locally on Isaac Sim 6.2):
https://docs.isaacsim.omniverse.nvidia.com/6.1.0/py/source/extensions/isaacsim.sensors.experimental.rtx/docs/index.html
https://github.com/isaac-sim/IsaacSim/tree/release/6.1/source/extensions/isaacsim.sensors.experimental.rtx/python/impl
https://docs.omniverse.nvidia.com/kit/docs/omni.ui/latest/omni.ui/omni.ui.ByteImageProvider.html
https://github.com/jrryzh/F2G-Pose/blob/main/src/f2g_pose/demo.py
"""

from __future__ import annotations

import asyncio
import builtins
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import itertools
import json
import os
from pathlib import Path
import runpy
import time
import threading
import traceback
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np


CAMERA_PATH = "/World/Camera"
CAMERAS = {"Camera": CAMERA_PATH,
           "Clair": "/World/fr3/fr3_hand/rsd455/RSD455/Camera_OmniVision_OV9782_Color"}
TARGET_PATH = "/World/tea_cup"
TARGET_PATHS = (TARGET_PATH, "/World/tea_infuser", "/World/blue_ceramic_plate",
                "/World/plate", "/World/cooking_area")
THREE_TARGET_PATHS = TARGET_PATHS[:3]
ALL_TARGETS = "All three"
OBJECT_COLORS = dict(zip(THREE_TARGET_PATHS,
                         ((30, 235, 245), (245, 80, 220), (255, 175, 40))))
IMAGE_WIDTH = 640
MAX_REQUEST_HZ = 10.0
SERVER_URL = "http://127.0.0.1:8765"
ANNOTATORS = ["rgb", "distance_to_image_plane", "instance_segmentation"]
ANNOTATOR_PARAMS = {"instance_segmentation": {"colorize": False}}
VERSION = "1.12"
MASK_SOURCES = {"isaac": "Isaac Sim instance segmentation",
                "sam": "SAM 2.1", "yolo": "YOLOE-26"}
INTEGRATION_DIR = Path(__file__).resolve().parent
# The separate pose server accepts one inference request at a time.
PREDICTION_LOCK = threading.Lock()


class FrameNotReady(Exception):
    """A temporary absence of a usable, aligned camera frame."""


def pinhole_intrinsics(optics, height, width):
    """Compute K only for the centered, undistorted USD camera supported here."""
    if optics["projection"] != "perspective":
        raise ValueError("This client requires a perspective camera.")
    f, ha, va = (float(optics[k]) for k in ("focal_length", "ha", "va"))
    if not np.isfinite([f, ha, va]).all() or min(f, ha, va) <= 0:
        raise ValueError("Camera focal length and apertures must be finite and positive.")
    if any(not np.isfinite(float(optics[k])) or abs(float(optics[k])) > 1e-9
           for k in ("hoff", "voff")):
        raise ValueError("This client requires zero camera aperture offsets.")
    if optics.get("distorted", False):
        raise ValueError("Lens distortion requires a separately calibrated input adapter.")
    if not (1 <= height <= 2048 and 1 <= width <= 2048):
        raise ValueError("The F2G worker accepts image dimensions up to 2048 pixels.")
    if abs((width / height) / (ha / va) - 1.0) > 0.002:
        raise ValueError("Camera filmback and capture aspect ratio do not agree.")
    return np.array([[width * f / ha, 0, width / 2],
                     [0, height * f / va, height / 2],
                     [0, 0, 1]], dtype=np.float32)


def usd_matrix_to_optical(usd_row_matrix, meters_per_unit):
    """Transpose USD's row-vector matrix and convert its camera basis/units."""
    transform = np.asarray(usd_row_matrix, dtype=np.float64).T.copy()
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Invalid camera world transform.")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)):
        raise ValueError("The camera hierarchy has scale, shear, or a reflection.")
    if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("Invalid stage length units.")
    transform[:3, 3] *= meters_per_unit
    return transform @ np.diag([1.0, -1.0, -1.0, 1.0])


def rendered_camera_transform(camera_params, meters_per_unit):
    """Use the rendered image's pose, including a moving wrist camera."""
    view = np.asarray(camera_params.get("cameraViewTransform", []), dtype=np.float64)
    if view.size != 16:
        raise FrameNotReady("Waiting for the rendered camera pose.")
    return usd_matrix_to_optical(np.linalg.inv(view.reshape(4, 4)), meters_per_unit)


def object_semantic_label(path):
    return "f2g_" + path.strip("/").replace("/", "_").lower()


def target_mask(instance_ids, info, target_path):
    """Combine the target's labeled instance and any labeled child meshes."""
    labels = info.get("idToLabels", {})
    if not isinstance(labels, dict):
        raise ValueError("instance_segmentation metadata has no idToLabels dictionary.")
    matched = {}
    for key, value in labels.items():
        if not isinstance(value, str):
            continue
        # Isaac can return an empty prim-path label for some imported meshes.
        # Its per-instance semantic token still identifies our exact object.
        semantics = info.get("idToSemantics", {})
        classes = semantics.get(key, semantics.get(str(key), {})).get("class", "")
        own_label = object_semantic_label(target_path)
        if (value == target_path or value.startswith(target_path + "/")
                or own_label in (s.strip() for s in classes.split(","))):
            matched[int(key)] = value or target_path
    if not matched:
        examples = list(labels.values())[:6]
        raise FrameNotReady(f"Waiting for {target_path}'s mask. Visible instance labels: {examples}")
    mask = np.isin(instance_ids, list(matched)).astype(np.uint8)
    return np.ascontiguousarray(mask), matched


def target_observations(instance_ids, info, depth, paths):
    """Separate masks from one snapshot; an unseen object never blocks others."""
    targets, skipped = [], {}
    for path in paths:
        try:
            mask, matched = target_mask(instance_ids, info, path)
            valid = int(np.count_nonzero((mask > 0) & (depth > 0)))
            if valid < 50:
                raise FrameNotReady(f"Only {valid} valid depth pixels; at least 50 are needed.")
            targets.append(dict(target_path=path, mask=mask, matched_instances=matched,
                                valid_pixels=valid))
        except FrameNotReady as error:
            skipped[path] = str(error)
    return targets, skipped


def external_observations(masks, depth, paths):
    """Use only selected segmenter masks, including empty responses."""
    targets, skipped = [], {}
    for path in paths:
        mask = masks[path]
        valid = int(np.count_nonzero((mask > 0) & (depth > 0)))
        if valid < 50:
            skipped[path] = f"Only {valid} valid depth pixels; at least 50 are needed."
        else:
            targets.append(dict(target_path=path, mask=mask, matched_instances={},
                                valid_pixels=valid))
    return targets, skipped


def common_frame_id(infos):
    """Reject mismatched IDs when Replicator supplies frameId metadata."""
    ids = []
    for info in infos:
        value = info.get("frameId")
        if value is not None:
            scalar = np.asarray(value)
            if scalar.size == 1 and scalar.dtype.kind in "iu":
                ids.append(int(scalar.reshape(-1)[0]))
    if len(set(ids)) > 1:
        raise FrameNotReady("Waiting for RGB, depth, and mask from the same rendered frame.")
    return ids[0] if ids else None


def validate_prediction(result, frame_id):
    if not result.get("ok") or result.get("frame_id") != frame_id:
        raise ValueError(f"Unexpected response for frame {frame_id}: {result}")
    transform = np.asarray(result["T_cam_obj"], dtype=np.float64)
    size = np.asarray(result["size_m"], dtype=np.float64)
    if (transform.shape != (4, 4) or size.shape != (3,)
            or not np.isfinite(transform).all() or not np.isfinite(size).all()
            or np.any(size <= 0)):
        raise ValueError("F2G returned invalid pose coordinates or dimensions.")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.01, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=0.01, rtol=0)):
        raise ValueError("F2G returned a transform that is not a rigid pose.")
    if transform[2, 3] <= 0:
        raise ValueError("F2G returned an object center behind the optical camera.")
    inference_ms = float(result["inference_ms"])
    if not np.isfinite(inference_ms) or inference_ms < 0:
        raise ValueError("F2G returned an invalid inference time.")
    return transform, size


def draw_line(image, start, end, color, radius=1):
    """Clip a segment before allocating samples, including extreme projections."""
    height, width = image.shape[:2]
    x0, y0 = map(float, start)
    x1, y1 = map(float, end)
    if not np.isfinite([x0, y0, x1, y1]).all():
        return
    dx, dy = x1 - x0, y1 - y0
    if not np.isfinite([dx, dy]).all():
        return
    low, high = 0.0, 1.0
    for p, q in ((-dx, x0), (dx, width - 1 - x0),
                 (-dy, y0), (dy, height - 1 - y0)):
        if abs(p) < 1e-15:
            if q < 0:
                return
        else:
            ratio = q / p
            if p < 0:
                low = max(low, ratio)
            else:
                high = min(high, ratio)
            if low > high:
                return
    ax, ay = x0 + low * dx, y0 + low * dy
    bx, by = x0 + high * dx, y0 + high * dy
    if not np.isfinite([ax, ay, bx, by]).all():
        return
    cv2.line(image, (round(ax), round(ay)), (round(bx), round(by)),
             (*color, 255), 2 * radius + 1, cv2.LINE_AA)


def pose_preview(rgb, mask, K, transform, size, *, rgba=None,
                 box_color=(30, 235, 245), mask_color=(245, 220, 50)):
    """RGBA preview only; never modifies any inference input array."""
    height, width = rgb.shape[:2]
    if rgba is None:
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., :3], rgba[..., 3] = rgb, 255
    inside = mask.astype(bool)
    interior = np.zeros_like(inside)
    interior[1:-1, 1:-1] = (inside[1:-1, 1:-1] & inside[:-2, 1:-1]
                            & inside[2:, 1:-1] & inside[1:-1, :-2]
                            & inside[1:-1, 2:])
    rgba[inside & ~interior, :3] = mask_color
    rotation, translation = transform[:3, :3], transform[:3, 3]
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    corners = (signs * size / 2.0) @ rotation.T + translation

    def segment(a, b, color, radius=1):
        if min(a[2], b[2]) <= 1e-4:
            return
        projected = np.vstack([a, b]) @ K.T
        pixels = projected[:, :2] / projected[:, 2:3]
        draw_line(rgba, pixels[0], pixels[1], color, radius)

    for a in range(8):
        for b in range(a + 1, 8):
            if np.count_nonzero(signs[a] != signs[b]) == 1:
                segment(corners[a], corners[b], box_color)
    length = float(np.max(size)) * 0.6
    for axis, color in enumerate([(255, 60, 60), (60, 235, 80), (70, 120, 255)]):
        segment(translation, translation + rotation[:, axis] * length, color, 2)
    return np.ascontiguousarray(rgba)


def request_json(url, *, body=None, timeout=30):
    """Loopback-only HTTP with proxy settings bypassed for this local service."""
    if not url.startswith(SERVER_URL + "/"):
        raise ValueError("This client only sends data to its local F2G worker.")
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/octet-stream"
    request = urllib.request.Request(url, data=body, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            payload = response.read(1024 * 1024 + 1)
    except urllib.error.HTTPError as error:
        detail = error.read(8192).decode("utf-8", errors="replace")
        raise RuntimeError(f"F2G HTTP {error.code}: {detail}") from error
    if len(payload) > 1024 * 1024:
        raise ValueError("Unexpectedly large response from the F2G worker.")
    return json.loads(payload)


def prediction_metadata(result, frame):
    transform, _ = validate_prediction(result, frame["frame_id"])
    result["T_world_obj"] = (frame["T_world_optical"] @ transform).tolist()
    result["camera_path"] = frame.get("camera_path", CAMERA_PATH)
    result["target_path"] = frame["target_path"]
    result["mask_source"] = frame.get("mask_source", MASK_SOURCES["isaac"])
    result["object_frame"] = "F2G canonical object frame"
    result["translation_units"] = "metres"
    result["K"] = frame["K"].tolist()
    result["image_size_hw"] = list(frame["depth"].shape)
    result["renderer_frame_id"] = frame["renderer_frame_id"]
    result["sample_sim_time_s"] = frame["sim_time_s"]
    result["sample_time_utc"] = frame["sample_time_utc"]
    result["valid_target_depth_pixels"] = frame["valid_pixels"]
    if "mask_rgb_header" in frame:
        result["mask_rgb_header"] = frame["mask_rgb_header"]
    return result


def predict_pose(frame):
    """Send exactly one object's mask with its immutable capture metadata."""
    started = time.perf_counter()
    buffer = io.BytesIO()
    np.savez(buffer, rgb=frame["rgb"], depth=frame["depth"], mask=frame["mask"],
             K=frame["K"], frame_id=np.array(frame["frame_id"], dtype=np.int64))
    result = prediction_metadata(request_json(SERVER_URL + "/predict", body=buffer.getvalue()), frame)
    result["request_and_preview_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def predict_frame(frame):
    """Worker thread: one capture, separate predictions, one coherent preview."""
    started = time.perf_counter()
    if "targets" not in frame:
        result = predict_pose(frame)
        preview = pose_preview(frame["rgb"], frame["mask"], frame["K"],
                               np.asarray(result["T_cam_obj"]), np.asarray(result["size_m"]))
    else:
        buffer = io.BytesIO()
        np.savez(buffer, rgb=frame["rgb"], depth=frame["depth"], K=frame["K"],
                 masks=np.stack([target["mask"] for target in frame["targets"]]),
                 frame_id=np.array(frame["frame_id"], dtype=np.int64))
        batch = request_json(SERVER_URL + "/predict_batch", body=buffer.getvalue())
        if (not batch.get("ok") or batch.get("frame_id") != frame["frame_id"]
                or len(batch.get("results", [])) != len(frame["targets"])):
            raise ValueError("Unexpected batched prediction response.")
        objects, preview = {}, None
        for target, prediction in zip(frame["targets"], batch["results"]):
            result = prediction_metadata(prediction, {**frame, **target})
            path = result["target_path"]
            color = OBJECT_COLORS[path]
            preview = pose_preview(frame["rgb"], target["mask"], frame["K"],
                                   np.asarray(result["T_cam_obj"]), np.asarray(result["size_m"]),
                                   rgba=preview, box_color=color, mask_color=color)
            objects[path] = result
        result = dict(ok=True, frame_id=frame["frame_id"], objects=objects,
                      mask_source=frame.get("mask_source", MASK_SOURCES["isaac"]),
                      camera_path=frame.get("camera_path", CAMERA_PATH),
                      skipped=frame["skipped"], sample_time_utc=frame["sample_time_utc"],
                      sample_sim_time_s=frame["sim_time_s"],
                      inference_ms=batch["inference_ms"], precision=batch["precision"],
                      timing_mode="one model batch; per-object inference_ms is amortized")
    result["request_and_preview_ms"] = (time.perf_counter() - started) * 1000.0
    return result, preview


def save_sample_files(frame, result):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if "objects" in result:
        name = "all-three" if result.get("mask_source", MASK_SOURCES["isaac"]) == MASK_SOURCES["isaac"] else "cup-infuser"
    else:
        name = result["target_path"].rsplit("/", 1)[-1]
    destination = (INTEGRATION_DIR / "outputs"
                   / f"isaac-{name}-{stamp}-{uuid.uuid4().hex[:6]}")
    destination.mkdir(parents=True, exist_ok=False)
    masks = (dict(masks=np.stack([target["mask"] for target in frame["targets"]]),
                  target_paths=np.array([target["target_path"] for target in frame["targets"]]))
             if "targets" in frame else dict(mask=frame["mask"]))
    np.savez(destination / "frame.npz", rgb=frame["rgb"], depth=frame["depth"],
             **masks, K=frame["K"],
             frame_id=np.array(frame["frame_id"], dtype=np.int64))
    (destination / "pose.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return str(destination)


class LivePoseClient:
    def __init__(self, camera_name=None):
        import omni.kit.app
        import omni.timeline
        import omni.ui as ui
        import omni.usd
        from pxr import Sdf, Usd, UsdGeom

        self.ui, self.Usd, self.UsdGeom, self.Sdf = ui, Usd, UsdGeom, Sdf
        self.context = omni.usd.get_context()
        self.stage = self.context.get_stage()
        if self.stage is None:
            raise RuntimeError("Open your living_lab scene first.")
        self.version = VERSION
        self.segmenter = os.environ.get("F2G_SEGMENTER", "isaac")
        if self.segmenter not in MASK_SOURCES:
            raise ValueError(f"Unknown F2G segmenter: {self.segmenter}")
        self._mask_bridge = None
        self._pose_publisher = None
        self.camera_names = tuple(name for name, path in CAMERAS.items() if self.stage.GetPrimAtPath(path))
        if camera_name is not None:
            if camera_name not in self.camera_names:
                raise ValueError(f"Camera not found: {camera_name}")
            self.camera_names = (camera_name,)
        self.camera_name = self.camera_names[0]
        self.camera_path = CAMERAS[self.camera_name]
        paths = TARGET_PATHS if self.segmenter == "isaac" else TARGET_PATHS[:2]
        self.target_paths = tuple(path for path in paths if self.stage.GetPrimAtPath(path))
        if not self.target_paths:
            raise RuntimeError("No configured objects found in the scene.")
        self.selection_paths = (ALL_TARGETS,) + self.target_paths
        group_label = ALL_TARGETS if self.segmenter == "isaac" else "Cup + infuser"
        self.target_path = ALL_TARGETS
        self.latest_results = {}
        self.app = omni.kit.app.get_app()
        self.timeline = omni.timeline.get_timeline_interface()
        self.sensor = self.camera_wrapper = self.layer = None
        self._camera_params = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="f2g-http")
        self._task = None
        self._alive, self._enabled = True, False
        self._condition = threading.Condition()
        self._pending_frame = self._completed = None
        self._worker = self._pool.submit(self._prediction_worker)
        self._generation = 0
        self._sequence = 0
        self._anchor = None
        self._last_renderer_id = None
        self._last_sim_time = None
        self._next_capture = 0.0
        self._last_log = 0.0
        self._last_wait_log = 0.0
        self._last_mask_received = 0.0
        self._arrivals = deque(maxlen=30)
        self._last_frame = None
        self.latest_result = None
        self._preview_rgba = np.full((2, 2, 4), 25, dtype=np.uint8)
        self._preview_rgba[..., 3] = 255
        self._provider = ui.ByteImageProvider()
        self._provider.set_data_array(self._preview_rgba.reshape(-1), [2, 2])
        title = "F2G-Pose | " + (camera_name or "object poses")
        self.window = ui.Window(title, width=770, height=810)
        with self.window.frame:
            with ui.VStack(spacing=5):
                with ui.HStack(height=25):
                    ui.Label("Camera", width=60)
                    self.camera_selector = ui.ComboBox(0, *self.camera_names)
                    self.camera_selector.model.add_item_changed_fn(self._on_camera_changed)
                self.target_selector = ui.ComboBox(
                    0, group_label, *(path.rsplit("/", 1)[-1] for path in self.target_paths), height=25)
                self.target_selector.model.add_item_changed_fn(self._on_target_changed)
                self.status = ui.Label("Starting...", word_wrap=True, height=42)
                self.metrics = ui.Label("Waiting for a pose estimate.", height=22)
                self.pose_text = ui.Label("", height=66, word_wrap=True)
                ui.ImageWithProvider(
                    self._provider,
                    fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT,
                    height=ui.Fraction(1),
                )
                self.legend = ui.Label(
                    self._legend_text(),
                    height=22)
                with ui.HStack(height=30, spacing=5):
                    ui.Button("Start / resume", clicked_fn=self.start)
                    ui.Button("Pause", clicked_fn=self.pause)
                    ui.Button("Save sample", clicked_fn=self.save_sample)
        self.window.set_visibility_changed_fn(self._on_visibility)

    def _legend_text(self):
        source = MASK_SOURCES[getattr(self, "segmenter", "isaac")]
        return (f"{source} masks | Cup: cyan | Infuser: magenta"
                + (" | Blue plate: orange" if source == MASK_SOURCES["isaac"] else ""))

    def _selected_paths(self):
        return (tuple(path for path in THREE_TARGET_PATHS if path in self.target_paths)
                if self.target_path == ALL_TARGETS else (self.target_path,))

    def _on_target_changed(self, model, item):
        self.set_target(self.selection_paths[model.get_item_value_model().as_int])

    def _on_camera_changed(self, model, item):
        self.set_camera(self.camera_names[model.get_item_value_model().as_int])

    def set_camera(self, name):
        if name not in self.camera_names:
            raise ValueError(f"Unknown camera: {name}")
        if name == self.camera_name:
            return
        resume = self._enabled
        self.pause()  # Invalidate old camera's in-flight requests before releasing capture.
        self._release_sensor()
        self.camera_name, self.camera_path = name, CAMERAS[name]
        self.latest_result = self._last_frame = None
        self.latest_results = {}
        self._arrivals.clear()
        self._anchor = self._last_renderer_id = None
        self.metrics.text = "Waiting for this camera's pose estimates."
        self.pose_text.text = ""
        self._preview_rgba = np.full((2, 2, 4), 25, dtype=np.uint8)
        self._preview_rgba[..., 3] = 255
        self._provider.set_data_array(self._preview_rgba.reshape(-1), [2, 2])
        selected = self.camera_selector.model.get_item_value_model()
        index = self.camera_names.index(name)
        if selected.as_int != index:
            selected.set_value(index)
        if resume:
            self.start()
        else:
            self._set_status(f"Camera: {name}. Press Start / resume.")

    def _prediction_worker(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: not self._alive or self._pending_frame is not None)
                if not self._alive:
                    return
                generation, frame = self._pending_frame
                self._pending_frame = None
            try:
                with PREDICTION_LOCK:
                    if not self._alive:
                        return
                    # A newer masked capture may arrive while the other camera
                    # occupies the server. Use it instead of the waiting frame.
                    with self._condition:
                        if self._pending_frame is not None:
                            generation, frame = self._pending_frame
                            self._pending_frame = None
                    outcome = predict_frame(frame)
            except Exception as error:
                outcome = error
            with self._condition:
                self._completed = (generation, frame, outcome)

    def _discard_pending(self):
        with self._condition:
            self._pending_frame = self._completed = None
        self._last_mask_received = 0.0
        bridge = getattr(self, "_mask_bridge", None)
        if bridge is not None:
            bridge.clear()

    def set_target(self, path):
        if path not in self.selection_paths:
            raise ValueError(f"Unknown target: {path}")
        if path == self.target_path:
            return
        self.target_path = path
        self._generation += 1  # Discard any previous target's pending request.
        self._discard_pending()
        self._last_renderer_id = None
        self._arrivals.clear()
        self._next_capture = 0.0
        self.latest_result = self._last_frame = None
        self.latest_results = {}
        self.metrics.text = "Waiting for this object's pose."
        self.pose_text.text = ""
        self._preview_rgba = np.full((2, 2, 4), 25, dtype=np.uint8)
        self._preview_rgba[..., 3] = 255
        self._provider.set_data_array(self._preview_rgba.reshape(-1), [2, 2])
        selected = self.target_selector.model.get_item_value_model()
        index = self.selection_paths.index(path)
        if selected.as_int != index:
            selected.set_value(index)
        self.legend.text = (self._legend_text() if path == ALL_TARGETS else
                            f"Yellow: {MASK_SOURCES[getattr(self, 'segmenter', 'isaac')]} mask | Cyan: box")
        self._set_status(f"Target: {path}. Waiting for object masks.", log=True)

    def _on_visibility(self, visible):
        if not visible:
            self.pause()

    def _set_status(self, message, *, log=False):
        if self._alive:
            self.status.text = message
        if log:
            print(f"[F2G] {message}")

    def _optics(self):
        prim = self.stage.GetPrimAtPath(self.camera_path)
        if not prim or not prim.IsA(self.UsdGeom.Camera):
            raise RuntimeError(f"Camera not found: {self.camera_path}")
        camera = self.UsdGeom.Camera(prim)
        at_time = self.Usd.TimeCode(self.timeline.get_current_time()
                                    * self.stage.GetTimeCodesPerSecond())
        legacy = prim.GetAttribute("cameraProjectionType")
        lens = prim.GetAttribute("omni:lensdistortion:model")
        distorted = (any("OmniLensDistortion" in item for item in prim.GetAppliedSchemas())
                     or (bool(legacy) and legacy.Get() not in (None, "", "pinhole"))
                     or (bool(lens) and lens.Get() not in (None, "")))
        return {
            "projection": str(camera.GetProjectionAttr().Get(at_time)),
            "focal_length": camera.GetFocalLengthAttr().Get(at_time),
            "ha": camera.GetHorizontalApertureAttr().Get(at_time),
            "va": camera.GetVerticalApertureAttr().Get(at_time),
            "hoff": camera.GetHorizontalApertureOffsetAttr().Get(at_time),
            "voff": camera.GetVerticalApertureOffsetAttr().Get(at_time),
            "distorted": distorted,
        }

    def _camera_transform(self):
        seconds = self.timeline.get_current_time()
        at_time = self.Usd.TimeCode(seconds * self.stage.GetTimeCodesPerSecond())
        prim = self.stage.GetPrimAtPath(self.camera_path)
        matrix = self.UsdGeom.XformCache(at_time).GetLocalToWorldTransform(prim)
        return usd_matrix_to_optical(
            matrix, float(self.UsdGeom.GetStageMetersPerUnit(self.stage)))

    def _setup_sensor(self):
        extension = "isaacsim.sensors.experimental.rtx"
        manager = self.app.get_extension_manager()
        if not manager.is_extension_enabled(extension):
            if not manager.set_extension_enabled_immediate(extension, True):
                raise RuntimeError(f"Could not enable Isaac Sim extension {extension}.")
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        if self.segmenter == "isaac":
            import isaacsim.core.experimental.utils.semantics as semantics_utils
        elif self._mask_bridge is None:
            bridge = runpy.run_path(str(INTEGRATION_DIR / "f2g_ros_masks.py"))["RosMaskBridge"]
            self._mask_bridge = bridge(self.segmenter, node_name=f"f2g_{self.camera_name.lower()}_masks")
        if self._pose_publisher is None:
            publisher = runpy.run_path(str(INTEGRATION_DIR / "f2g_ros_predictions.py"))["RosPredictionPublisher"]
            self._pose_publisher = publisher(self.camera_name)

        optics_before = self._optics()
        height = int(round(IMAGE_WIDTH * float(optics_before["va"]) / float(optics_before["ha"])))
        pinhole_intrinsics(optics_before, height, IMAGE_WIDTH)
        before = self._camera_transform()
        # CameraSensor can adopt authored asset render products; avoid taking
        # ownership of another tool's persistent render product.
        for prim in self.stage.Traverse():
            if prim.GetTypeName() != "RenderProduct" or str(prim.GetPath()).startswith("/Render"):
                continue
            relation = prim.GetRelationship("camera")
            if relation and [str(p) for p in relation.GetTargets()] == [self.camera_path]:
                raise RuntimeError(
                    f"Camera already has an authored render product at {prim.GetPath()}. "
                    "Copy this message so the adapter can use that product explicitly.")
        self.layer = self.Sdf.Layer.CreateAnonymous("f2g_live_session.usda")
        self.stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        try:
            with self.Usd.EditContext(self.stage, self.layer):
                if self.segmenter == "isaac":
                    for path in self.target_paths:
                        semantics_utils.add_labels(self.stage.GetPrimAtPath(path),
                                                   labels=[object_semantic_label(path)], taxonomy="class")
                self.camera_wrapper = RtxCamera(self.camera_path, reset_xform_op_properties=False)
                self.sensor = CameraSensor(
                    self.camera_wrapper, resolution=(height, IMAGE_WIDTH),
                    annotators=ANNOTATORS if self.segmenter == "isaac" else ANNOTATORS[:2],
                    annotator_init_params=ANNOTATOR_PARAMS if self.segmenter == "isaac" else {},
                )
            if self.camera_name == "Clair":
                import omni.replicator.core as rep
                self._camera_params = rep.AnnotatorRegistry.get_annotator("CameraParams")
                self._camera_params.attach(str(self.sensor.render_product.GetPath()))
            self.height, self.width = map(int, self.sensor.resolution)
            # CameraSensor enforces square pixels; use the effective values.
            self.K = pinhole_intrinsics(self._optics(), self.height, self.width)
            if not np.allclose(before, self._camera_transform(), rtol=0, atol=1e-6):
                raise RuntimeError("Camera pose changed during sensor setup; capture was stopped.")
        except Exception:
            self._release_sensor()
            raise
        print("[F2G] CAPTURE_CONFIG " + json.dumps({
            "camera": self.camera_path, "targets": self.target_paths,
            "width": self.width, "height": self.height, "K": self.K.tolist(),
            "meters_per_stage_unit": self.UsdGeom.GetStageMetersPerUnit(self.stage),
            "max_request_hz": MAX_REQUEST_HZ,
            "mask_source": MASK_SOURCES[self.segmenter],
        }))

    def _check_fixed_camera(self):
        current = self._camera_transform()
        if self._anchor is None:
            self._anchor = current.copy()
            self.K = pinhole_intrinsics(self._optics(), self.height, self.width)
        elif self.camera_name == "Camera" and not np.allclose(current, self._anchor, atol=1e-5, rtol=0):
            raise RuntimeError("Camera moved. Keep it fixed, then press Start / resume.")
        current_K = pinhole_intrinsics(self._optics(), self.height, self.width)
        if not np.allclose(current_K, self.K, rtol=1e-6, atol=1e-5):
            raise RuntimeError("Camera calibration changed. Press Start / resume when ready.")
        return current

    def _capture(self):
        # No await between annotator reads. Copy aliased Warp buffers before
        # allowing the app to render again or handing arrays to a worker.
        annotators = ANNOTATORS if self.segmenter == "isaac" else ANNOTATORS[:2]
        captures = [self.sensor.get_data(name) for name in annotators]
        if any(data is None for data, _ in captures):
            raise FrameNotReady("Warming up camera data. Keep simulation playing.")
        renderer_id = common_frame_id([info for _, info in captures])
        if renderer_id is not None and renderer_id == self._last_renderer_id:
            raise FrameNotReady("Waiting for a new camera frame.")
        arrays = [np.array(data.numpy() if hasattr(data, "numpy") else data, copy=True)
                  for data, _ in captures]
        rgb, depth = arrays[:2]
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        shape = (self.height, self.width)
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[:2] != shape
                or rgb.shape[2] not in (3, 4) or depth.shape != shape):
            raise RuntimeError(f"Unexpected camera arrays: RGB {rgb.shape}/{rgb.dtype}, "
                               f"depth {depth.shape}; expected {shape}.")
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        # distance_to_image_plane is already Z-depth in metres, independent
        # of the USD stage's modelling units. Invalid background stays zero.
        depth[~np.isfinite(depth) | (depth <= 0) | (depth > 1000)] = 0
        self._last_renderer_id = renderer_id
        self._sequence += 1
        frame = {
            "rgb": np.ascontiguousarray(rgb[..., :3]), "depth": depth,
            "K": self.K.copy(), "frame_id": self._sequence,
            "renderer_frame_id": renderer_id,
            "camera_path": self.camera_path,
            "T_world_optical": (rendered_camera_transform(self._camera_params.get_data(),
                                   float(self.UsdGeom.GetStageMetersPerUnit(self.stage)))
                                if self._camera_params is not None else self._check_fixed_camera()),
            "sim_time_s": float(self.timeline.get_current_time()),
            "sample_time_utc": datetime.now(timezone.utc).isoformat(),
            "mask_source": MASK_SOURCES[self.segmenter],
        }
        if self.segmenter != "isaac":
            return frame
        ids = arrays[2]
        if ids.ndim == 3 and ids.shape[-1] == 1:
            ids = ids[..., 0]
        if ids.shape != shape:
            raise RuntimeError(f"Unexpected instance array: {ids.shape}; expected {shape}.")
        if getattr(self, "_pose_publisher", None) is not None:
            masks = {}
            for path in TARGET_PATHS[:2]:
                try:
                    masks[path] = target_mask(ids, captures[2][1], path)[0]
                except FrameNotReady:
                    pass
            self._publish_pointcloud(frame, masks)
        targets, skipped = target_observations(ids, captures[2][1], depth, self._selected_paths())
        if not targets:
            raise FrameNotReady("; ".join(f"{path}: {reason}" for path, reason in skipped.items()))
        frame.update(dict(targets=targets, skipped=skipped) if self.target_path == ALL_TARGETS
                     else targets[0])
        return frame

    def _publish_pointcloud(self, frame, masks):
        publisher = getattr(self, "_pose_publisher", None)
        if publisher is not None:
            publisher.camera_name = self.camera_name.lower()
            publisher.publish_pointcloud(frame, masks)

    def _receive_masks(self, server_ready=True):
        """Queue poses only after masks return for the exact cached RGB-D capture."""
        if self._mask_bridge is None:
            return
        mask_paths = tuple(path for path in TARGET_PATHS[:2] if path in self.target_paths)
        received = self._mask_bridge.poll(self.camera_name.lower(), mask_paths)
        if received is None:
            source = MASK_SOURCES[self.segmenter]
            if not self._mask_bridge.publishers_present(self.camera_name.lower(), mask_paths):
                self._set_status(f"Waiting for {source} to connect. If it was stopped, restart the combined launch.")
            elif time.perf_counter()-self._last_mask_received > 2:
                self._set_status(f"Waiting for new {source} masks. Draw object boxes if prompted; keep segmentation running.")
            return
        self._last_mask_received = time.perf_counter()
        frame, masks = received
        self._publish_pointcloud(frame, masks)
        targets, skipped = external_observations(masks, frame["depth"], self._selected_paths())
        if not targets:
            self._set_status("Waiting for a visible cup or infuser mask.")
            return
        if not server_ready:
            preview = np.empty((*frame["rgb"].shape[:2], 4), dtype=np.uint8)
            preview[..., :3], preview[..., 3] = frame["rgb"], 255
            for target in targets:
                inside = target["mask"].astype(bool)
                color = OBJECT_COLORS[target["target_path"]]
                preview[inside, :3] = (preview[inside, :3] * .6 + np.array(color) * .4).astype(np.uint8)
            self._preview_rgba = preview
            self._provider.set_data_array(preview.reshape(-1), [self.width, self.height])
            self._set_status("Masks ready. Waiting for the F2G server; start it in another terminal.")
            return
        frame.update(dict(targets=targets, skipped=skipped) if self.target_path == ALL_TARGETS
                     else targets[0])
        with self._condition:
            self._pending_frame = (self._generation, frame)
            self._condition.notify()

    def start(self):
        if not self._alive:
            raise RuntimeError("This client is closed. Run the launcher again.")
        if self.context.get_stage() != self.stage:
            self._set_status("The stage changed. Run the launcher again.", log=True)
            return
        self.window.visible = True
        self._enabled = True
        self._generation += 1
        self._discard_pending()
        self._anchor = None
        self._last_renderer_id = None
        self._arrivals.clear()
        self._next_capture = 0.0
        self._set_status("Starting camera capture. F2G connects when its server is ready.", log=True)
        if self._task is None or self._task.done():
            self._task = asyncio.ensure_future(self._run())

    def pause(self):
        self._enabled = False
        self._generation += 1
        self._discard_pending()
        self._set_status("Paused. The image shows the last completed estimate.")

    async def _run(self):
        loop = asyncio.get_running_loop()
        healthy, errors, was_playing = False, 0, False
        health_check, next_health_check = None, 0.0
        while self._alive:
            await self.app.post_update_async()
            if self.context.get_stage() != self.stage:
                self._set_status("Stage changed. Run the launcher in the new scene.", log=True)
                self._enabled = False
                return
            if self._enabled and self.timeline.is_playing():
                sim_time = float(self.timeline.get_current_time())
                if self._last_sim_time is not None and sim_time < self._last_sim_time:
                    self._generation += 1
                    self._discard_pending()
                    self._arrivals.clear()
                    self._next_capture = 0.0
                self._last_sim_time = sim_time
            # One frame may be processing and one newest frame waiting. The
            # worker starts queued work without waiting for a GUI/render tick.
            with self._condition:
                completed, self._completed = self._completed, None
            if completed is not None:
                generation, frame, outcome = completed
                if (self._enabled and healthy and generation == self._generation
                        and self.timeline.is_playing()):
                    try:
                        if isinstance(outcome, Exception):
                            raise outcome
                        result, preview = outcome
                        self._check_fixed_camera()
                        errors = 0
                        self._accept_result(frame, result, preview)
                    except Exception as error:
                        service_error = (isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))
                                         or isinstance(error.__cause__, urllib.error.HTTPError)
                                         and error.__cause__.code >= 500)
                        if service_error:
                            healthy, errors = False, 0
                            self._generation += 1
                            self._discard_pending()
                            next_health_check = time.perf_counter() + 1.0
                            self._set_status("F2G server unavailable. Segmentation continues; reconnecting.", log=True)
                            continue
                        errors += 1
                        self._next_capture = time.perf_counter() + 1.0
                        self._set_status(f"Inference request failed ({errors}/3): {error}", log=True)
                        if errors >= 3:
                            self.pause()
                            self._set_status(f"Stopped after three failed requests: {error}", log=True)
                            healthy, errors = False, 0
            if not self._enabled:
                continue
            if not self.timeline.is_playing():
                if was_playing:
                    self._generation += 1
                    self._discard_pending()
                    self._last_renderer_id = None
                    self._arrivals.clear()
                was_playing = False
                self._set_status("Waiting for Isaac Sim Play. The image is the last completed estimate.")
                continue
            was_playing = True
            generation = self._generation
            try:
                # Camera capture and segmentation never wait for the pose server.
                if health_check is not None and health_check.done():
                    try:
                        health = health_check.result()
                        healthy = bool(health.get("ready") and (
                            self.target_path != ALL_TARGETS or health.get("batch_supported")))
                    except Exception:
                        healthy = False
                    health_check = None
                    next_health_check = time.perf_counter() + 1.0
                    if healthy:
                        self._set_status("F2G server connected. Waiting for the next object masks.", log=True)
                if not healthy and health_check is None and time.perf_counter() >= next_health_check:
                    health_check = loop.run_in_executor(
                        None, lambda: request_json(SERVER_URL + "/health", timeout=1))
                if self._mask_bridge is not None:
                    self._receive_masks(server_ready=healthy)
                if time.perf_counter() < self._next_capture:
                    continue
                if self.sensor is None:
                    self._setup_sensor()
                    self._set_status("Camera attached. Waiting for its first rendered RGB-D frame.", log=True)
                    continue
                self._check_fixed_camera()
                frame = self._capture()
            except FrameNotReady as error:
                now = time.perf_counter()
                self._set_status(str(error))
                if now - self._last_wait_log > 8.0:
                    self._last_wait_log = now
                    print(f"[F2G] {error}")
                continue
            except Exception as error:
                self.pause()
                self._set_status(f"Stopped: {error}", log=True)
                traceback.print_exc()
                healthy = False
                continue
            self._next_capture = max(self._next_capture + 1.0 / MAX_REQUEST_HZ,
                                     time.perf_counter())
            if self.segmenter != "isaac":
                self._mask_bridge.submit(self.camera_name.lower(), frame)
                continue
            if not healthy:
                self._set_status("Camera ready. Waiting for the F2G server; start it in another terminal.")
                continue
            with self._condition:
                self._pending_frame = (generation, frame)
                self._condition.notify()

    def _accept_result(self, frame, result, preview):
        now = time.perf_counter()
        self._arrivals.append(now)
        hz = ((len(self._arrivals) - 1) / (self._arrivals[-1] - self._arrivals[0])
              if len(self._arrivals) > 1 else 0.0)
        result["observed_pose_updates_hz"] = hz
        self.latest_result, self._last_frame = result, frame
        self.latest_results = result.get("objects", {result.get("target_path"): result})
        publisher = getattr(self, "_pose_publisher", None)
        if publisher is not None:
            publisher.camera_name = self.camera_name.lower()
            publisher.publish(frame, result)
        for item in self.latest_results.values():
            item["observed_pose_updates_hz"] = hz
        self._preview_rgba = preview
        self._provider.set_data_array(preview.reshape(-1), [self.width, self.height])
        if "objects" in result:
            absent = ", ".join(path.rsplit("/", 1)[-1] for path in result["skipped"])
            self._set_status(f"LIVE | {len(self.latest_results)}/{len(self._selected_paths())} objects | {self.width} x {self.height}"
                             + (f" | Unavailable: {absent}" if absent else ""))
            self.pose_text.text = "\n".join(
                f"{path.rsplit('/', 1)[-1]} world XYZ (m): "
                + ", ".join(f"{v:+.3f}" for v in np.asarray(item['T_world_obj'])[:3, 3])
                for path, item in self.latest_results.items())
            rate_name = "All-object updates"
        else:
            self._set_status(f"LIVE | {self.target_path} | {self.width} x {self.height} | "
                             f"depth pixels: {frame['valid_pixels']}")
            camera_xyz = np.asarray(result["T_cam_obj"])[:3, 3]
            world_xyz = np.asarray(result["T_world_obj"])[:3, 3]
            size = result["size_m"]
            self.pose_text.text = (
                f"Camera XYZ (m): {camera_xyz[0]:+.3f}, {camera_xyz[1]:+.3f}, {camera_xyz[2]:+.3f}   "
                f"Size (m): {size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f}\n"
                f"World XYZ (m): {world_xyz[0]:+.3f}, {world_xyz[1]:+.3f}, {world_xyz[2]:+.3f}")
            rate_name = "Pose updates"
        self.metrics.text = (f"{rate_name}: {hz:.1f} Hz | F2G: {result['inference_ms']:.1f} ms | "
                             f"Request + preview: {result['request_and_preview_ms']:.1f} ms")
        if now - self._last_log > 5.0:
            self._last_log = now
            print(f"[F2G] LIVE targets={list(self.latest_results)} frame={frame['frame_id']} "
                  f"updates={hz:.2f}Hz inference={result['inference_ms']:.1f}ms")

    def save_sample(self):
        if self.latest_result is None:
            self._set_status("A completed estimate is needed before saving a sample.")
            return
        frame = self._last_frame
        result = json.loads(json.dumps(self.latest_result))

        async def save():
            try:
                destination = await asyncio.get_running_loop().run_in_executor(
                    None, save_sample_files, frame, result)
                self._set_status(f"Saved frame.npz and pose.json to {destination}", log=True)
            except Exception as error:
                self._set_status(f"Could not save the sample: {error}", log=True)

        asyncio.ensure_future(save())

    def _release_sensor(self):
        if getattr(self, "_camera_params", None) is not None:
            self._camera_params.detach()
            self._camera_params = None
        if self.sensor is not None:
            product_path = self.sensor.render_product.GetPath()
            # Isaac 6.1/6.2's destructor implementation. Call it explicitly:
            # retained traceback frames can otherwise keep the sensor alive.
            self.sensor._invalidate_sensor()
            self.sensor = None
            # Native Hydra authoring can escape our session EditContext. Its
            # destructor removes the owned prim but can leave products targets.
            root = self.stage.GetRootLayer()

            def remove_owned_target(path):
                relationship = root.GetRelationshipAtPath(path)
                if relationship is not None and relationship.name == "products":
                    relationship.targetPathList.RemoveItemEdits(product_path)

            root.Traverse(self.Sdf.Path("/Render"), remove_owned_target)
        self.camera_wrapper = None
        if self.layer is not None:
            paths = self.stage.GetSessionLayer().subLayerPaths
            if self.layer.identifier in paths:
                paths.remove(self.layer.identifier)
            self.layer = None

    def close(self):
        if not self._alive:
            return
        self.pause()
        self._alive = False
        with self._condition:
            self._condition.notify()
        self._release_sensor()
        if self._mask_bridge is not None:
            self._mask_bridge.close()
            self._mask_bridge = None
        if self._pose_publisher is not None:
            self._pose_publisher.close()
            self._pose_publisher = None
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.window.set_visibility_changed_fn(lambda visible: None)
        self.window.destroy()
        print("[F2G] Client closed. Its session edits and capture resources were released.")


class CameraClients:
    """Keep both camera streams alive; the fixed view remains the legacy default."""

    both_cameras = True

    def __init__(self):
        self.clients = {}
        try:
            for name in CAMERAS:
                self.clients[name] = LivePoseClient(camera_name=name)
        except Exception:
            self.close()
            raise

    def __getattr__(self, name):
        return getattr(self.clients["Camera"], name)

    def start(self):
        for client in self.clients.values():
            client.start()

    def close(self):
        first_error = None
        for client in self.clients.values():
            try:
                client.close()
            except Exception as error:
                first_error = first_error or error
        if first_error is not None:
            raise first_error


def launch(both_cameras=False):
    import omni.usd

    previous = getattr(builtins, "F2G_LIVE", None)
    stage = omni.usd.get_context().get_stage()
    if previous is not None and previous._alive:
        if (previous.stage == stage and getattr(previous, "version", None) == VERSION
                and getattr(previous, "segmenter", "isaac") == os.environ.get("F2G_SEGMENTER", "isaac")
                and getattr(previous, "both_cameras", False) == both_cameras):
            previous.start()
            print("[F2G] Reusing the existing camera client.")
            return previous
        previous.close()
    client = CameraClients() if both_cameras else LivePoseClient()
    builtins.F2G_LIVE = client
    client.start()
    return client


if __name__ == "__main__":
    launch()
