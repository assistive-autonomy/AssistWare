#!/usr/bin/env python3
"""Local F2G-Pose worker for an Isaac Sim RGB-D camera client.

Run inside the installed F2G environment:
    python f2g_pose_server.py --warmup

GET http://127.0.0.1:8765/health reports readiness.
POST /predict accepts application/octet-stream containing np.savez output:
rgb uint8 HxWx3, depth float32 HxW in metres, one-object mask bool/uint8 HxW,
K float32/float64 3x3, and optional scalar integer frame_id.
POST /predict_batch shares rgb/depth/K and accepts masks uint8/bool NxHxW,
for one to three objects. One persistent GPU worker executes one model batch.
Use np.savez, not np.savez_compressed. The service accepts only loopback traffic.

T_cam_obj maps object coordinates into optical-camera coordinates: x right,
y down, z forward. inference_ms measures the complete predict() call, including
preprocessing and GPU/CPU copies. It excludes network transfer and input parsing.
Source API: https://github.com/jrryzh/F2G-Pose/blob/main/src/f2g_pose/estimator.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
import zipfile

import numpy as np

MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_IMAGE_SIDE = 2048
MAX_NPY_HEADER_BYTES = 4096
MAX_BATCH = 3
REQUIRED_KEYS = {"rgb", "depth", "mask", "K"}


class PayloadError(ValueError):
    """The request does not satisfy the RGB-D input contract."""


def _validate_header(key: str, shape: tuple[int, ...], dtype: np.dtype) -> None:
    if dtype.hasobject:
        raise PayloadError("Object arrays are forbidden.")
    if key == "rgb":
        valid = (len(shape) == 3 and shape[2] == 3 and dtype == np.dtype("uint8"))
    elif key == "depth":
        valid = len(shape) == 2 and dtype == np.dtype("float32")
    elif key == "mask":
        valid = len(shape) == 2 and dtype in (np.dtype("bool"), np.dtype("uint8"))
    elif key == "masks":
        valid = (len(shape) == 3 and 1 <= shape[0] <= MAX_BATCH
                 and dtype in (np.dtype("bool"), np.dtype("uint8")))
    elif key == "K":
        valid = shape == (3, 3) and dtype in (np.dtype("float32"), np.dtype("float64"))
    else:
        valid = shape == () and dtype.kind in "iu" and dtype.itemsize <= 8
    if not valid:
        raise PayloadError(f"Unexpected shape or dtype for {key}: {shape}, {dtype}.")
    if key in ("rgb", "depth", "mask", "masks"):
        sides = shape[-2:] if key == "masks" else shape[:2]
        if not all(1 <= side <= MAX_IMAGE_SIDE for side in sides):
            raise PayloadError(f"Image dimensions must be between 1 and {MAX_IMAGE_SIDE}.")


def parse_payload(body: bytes, *, batch=False) -> dict[str, Any]:
    """Validate sizes and NPY headers before allowing NumPy to allocate arrays."""
    if not body or len(body) > MAX_BODY_BYTES:
        raise PayloadError("The NPZ body must be nonempty and at most 32 MiB.")
    mask_key = "masks" if batch else "mask"
    required = (REQUIRED_KEYS - {"mask"}) | {mask_key}
    allowed = required | {"frame_id"}
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            expected_names = {f"{key}.npy" for key in allowed}
            if len(names) != len(set(names)) or not set(names) <= expected_names:
                raise PayloadError("The NPZ contains duplicate or unexpected entries.")
            if not {f"{key}.npy" for key in required} <= set(names):
                raise PayloadError(f"The NPZ must contain rgb, depth, {mask_key}, and K.")
            if sum(entry.file_size for entry in entries) > MAX_BODY_BYTES:
                raise PayloadError("The total array size exceeds 32 MiB.")
            for entry in entries:
                if entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1:
                    raise PayloadError("Only uncompressed, unencrypted np.savez files are accepted.")
                if entry.compress_size != entry.file_size:
                    raise PayloadError("Inconsistent uncompressed ZIP entry size.")
                with archive.open(entry) as stream:
                    version = np.lib.format.read_magic(stream)
                    readers = {
                        (1, 0): np.lib.format.read_array_header_1_0,
                        (2, 0): np.lib.format.read_array_header_2_0,
                    }
                    if version not in readers:
                        raise PayloadError("Only NPY format versions 1.0 and 2.0 are accepted.")
                    shape, _, dtype = readers[version](stream, max_header_size=MAX_NPY_HEADER_BYTES)
                    _validate_header(entry.filename[:-4], shape, dtype)
                    if stream.tell() + math.prod(shape) * dtype.itemsize != entry.file_size:
                        raise PayloadError("The array shape does not match its stored byte count.")
        with np.load(io.BytesIO(body), allow_pickle=False, max_header_size=MAX_NPY_HEADER_BYTES) as loaded:
            arrays = {key: loaded[key] for key in loaded.files}
    except PayloadError:
        raise
    except (ValueError, TypeError, OverflowError, OSError, EOFError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise PayloadError(f"Invalid NPZ payload: {exc}") from exc

    rgb, depth, mask, K = (arrays[key] for key in ("rgb", "depth", mask_key, "K"))
    if rgb.shape[:2] != depth.shape or depth.shape != mask.shape[-2:]:
        raise PayloadError("RGB, depth, and mask must have identical aligned HxW dimensions.")
    if not np.isin(mask, [0, 1, 255]).all():
        raise PayloadError("Mask must select one object using only 0/1 or 0/255 values.")
    if (not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or abs(K[0, 1]) > 1e-6 or abs(K[1, 0]) > 1e-6
            or not np.allclose(K[2], [0, 0, 1], rtol=0, atol=1e-6)):
        raise PayloadError("K must be a finite pinhole matrix with positive focal lengths and zero skew.")
    foreground = mask > 0
    valid = foreground & np.isfinite(depth) & (depth > 0) & (depth <= 1000)
    if np.any(np.count_nonzero(valid, axis=(-2, -1)) < 50):
        raise PayloadError("At least 50 valid foreground depth pixels are required.")
    return {
        "rgb": np.ascontiguousarray(rgb),
        "depth": np.ascontiguousarray(depth),
        mask_key: np.ascontiguousarray(foreground),
        "K": np.ascontiguousarray(K),
        "frame_id": int(arrays["frame_id"].item()) if "frame_id" in arrays else None,
    }


class PoseHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, estimator: Any, device: str, checkpoint: Path,
                 precision="radio_fp16", preprocess_workers=3):
        self.estimator = estimator
        self.device = device
        self.checkpoint = str(checkpoint)
        self.precision = precision
        self.preprocess_workers = preprocess_workers
        self.prediction_lock = threading.Lock()
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="f2g-gpu")
        super().__init__(("127.0.0.1", port), PoseRequestHandler)

    def predict(self, rgb, depth, K, masks):
        from f2g_batch import predict_batch
        # CUDA handles/autotuning belong to the worker thread. Reuse the same
        # warmed thread instead of rebuilding them for every HTTP connection.
        return self._gpu.submit(predict_batch, self.estimator, rgb, depth, K, masks,
                                precision=self.precision,
                                preprocess_workers=self.preprocess_workers).result()

    def server_close(self):
        super().server_close()
        self._gpu.shutdown(wait=True, cancel_futures=True)


class PoseRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(10.0)

    def log_message(self, format: str, *args: Any) -> None:
        pass  # Camera-rate requests would otherwise flood the terminal.

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        self.close_connection = True
        data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        self._json(code, {"ok": False, "error": message or self.responses.get(code, ("HTTP error",))[0]})

    def do_GET(self) -> None:
        if self.path != "/health":
            self._json(404, {"ok": False, "error": "Unknown endpoint."})
            return
        self._json(200, {
            "ok": True, "ready": True, "device": self.server.device,
            "model": "F2G-Pose", "checkpoint": self.server.checkpoint,
            "busy": self.server.prediction_lock.locked(),
            "batch_supported": True, "max_batch": MAX_BATCH, "precision": self.server.precision,
        })

    def do_POST(self) -> None:
        if self.path not in ("/predict", "/predict_batch"):
            self._json(404, {"ok": False, "error": "Unknown endpoint."})
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
            self._json(415, {"ok": False, "error": "Content-Type must be application/octet-stream."})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None:
            self._json(400, {"ok": False, "error": "Transfer-Encoding is not supported; supply Content-Length."})
            return
        if not lengths:
            self._json(411, {"ok": False, "error": "Content-Length is required."})
            return
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            self._json(400, {"ok": False, "error": "A single integer Content-Length is required."})
            return
        if len(lengths[0]) > 10:
            self._json(413, {"ok": False, "error": "Body length exceeds 32 MiB."})
            return
        length = int(lengths[0])
        if not 0 < length <= MAX_BODY_BYTES:
            self._json(413, {"ok": False, "error": "Body length must be between 1 byte and 32 MiB."})
            return
        if not self.server.prediction_lock.acquire(blocking=False):
            self._json(503, {"ok": False, "error": "busy", "retry_after_ms": 50})
            return
        try:
            body = self.rfile.read(length)
            if len(body) != length:
                raise PayloadError("Request body is shorter than Content-Length.")
            batch = self.path == "/predict_batch"
            inputs = parse_payload(body, batch=batch)
            started = time.perf_counter()
            results = self.server.predict(inputs["rgb"], inputs["depth"], inputs["K"],
                                          inputs["masks"] if batch else inputs["mask"][None])
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            predictions = []
            for result in results:
                transform, size = np.asarray(result["T_cam_obj"]), np.asarray(result["size_m"])
                if (transform.shape != (4, 4) or size.shape != (3,)
                        or not np.isfinite(transform).all() or not np.isfinite(size).all()):
                    raise RuntimeError("Estimator returned an invalid transform or size.")
                predictions.append(dict(ok=True, frame_id=inputs["frame_id"],
                                        T_cam_obj=transform.tolist(), size_m=size.tolist(),
                                        inference_ms=elapsed_ms / len(results)))
            self._json(200, dict(ok=True, frame_id=inputs["frame_id"], results=predictions,
                                 inference_ms=elapsed_ms, precision=self.server.precision)
                       if batch else {**predictions[0], "inference_ms": elapsed_ms})
        except (PayloadError, ValueError) as exc:
            self._json(400, {"ok": False, "error": str(exc)})
        except (socket.timeout, TimeoutError):
            self._json(408, {"ok": False, "error": "Request body timed out."})
        except Exception as exc:
            self._json(500, {"ok": False, "error": f"Inference failed: {type(exc).__name__}: {exc}"})
        finally:
            self.server.prediction_lock.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_root = (Path.home() / "f2g_pose_work" if (Path.home() / "f2g_pose_work").is_dir()
                    else Path.home() / "f2g_pose_home")
    parser.add_argument("--repo", type=Path,
                        default=Path(os.environ.get("F2G_ROOT", str(default_root))) / "F2G-Pose")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16", "radio_bf16", "radio_fp16"),
                        default="radio_fp16")
    parser.add_argument("--preprocess-workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--warmup", action="store_true", help="Run the bundled ROPE example once before serving.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    repo = args.repo.expanduser().resolve()
    checkpoint = repo / "weights/f2g-pose.pt"
    radio_repo = repo / "third_party_local/RADIO"
    radio_checkpoint = repo / "weights/radio-v2.5-l_half.pth.tar"
    for path in (checkpoint, radio_repo / "hubconf.py", radio_checkpoint):
        if not path.is_file():
            parser.error(f"Missing installation file: {path}")

    from f2g_pose import PoseEstimator  # Loaded only when starting the actual worker.
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = args.precision != "fp32"
    torch.backends.cudnn.allow_tf32 = args.precision != "fp32"
    torch.backends.cudnn.benchmark = True

    print(f"Loading F2G-Pose on {args.device} from {checkpoint} ...", flush=True)
    estimator = PoseEstimator(
        checkpoint, radio_repository=radio_repo,
        radio_checkpoint=radio_checkpoint, device=args.device,
    )
    with PoseHTTPServer(args.port, estimator, args.device, checkpoint, args.precision,
                        args.preprocess_workers) as server:
        if args.warmup:
            from f2g_pose.io import load_inputs

            example = repo / "examples/rope"
            rgb, depth, K, mask = load_inputs(
                example / "rgb.png", example / "depth.npy", example / "mask.png", example / "K.txt",
            )
            server.predict(rgb, depth, K, np.stack([mask] * MAX_BATCH))
            print("Bundled example warmup passed.", flush=True)
        print(f"READY http://127.0.0.1:{args.port}/health — Ctrl+C to stop", flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            print("\nStopping F2G-Pose worker.", flush=True)


if __name__ == "__main__":
    main()
