"""Run P2PNet recorded-video and RTSP inference workflows.

Exports reusable model-loading, frame-inference, and multi-camera monitoring APIs.
"""

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import pickle
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import cv2
import numpy as np
import torch
from PIL import Image


MODEL_ROOT = Path(__file__).resolve().parent
REPOSITORY = MODEL_ROOT / "original_repo"
LIVE_WINDOW_NAME = "P2PNet Live Crowd Monitoring"
COUNT_UPDATE_INTERVAL = 5.0
sys.path.insert(0, str(REPOSITORY))

from inference.device import resolve_device
from inference.run_frames import image_tensor, resize_dimensions
from inference.onnx_backend import OnnxRuntimeModel
from inference.postprocessing import DetectionPostProcessor
from inference.performance import (
    ProcessResourceMonitor,
    RollingPerformance,
    RunningStats,
)
from inference.zones import (
    AsyncWindowMedianAggregator,
    DEFAULT_WINDOW_SECONDS,
    camera_config_path,
    check_frame_compatibility,
    find_camera_config_path,
    load_camera_config,
    occupancy_details,
    ZoneAssigner,
    zone_overlaps,
)
from models import build_model


class CountUpdateTimer:
    def __init__(self):
        self.last_attempt_at = None

    def is_due(self):
        now = time.monotonic()
        if (
            self.last_attempt_at is None
            or now - self.last_attempt_at >= COUNT_UPDATE_INTERVAL
        ):
            self.last_attempt_at = now
            return True
        return False

    def seconds_until_due(self):
        if self.last_attempt_at is None:
            return 0.0
        return max(
            0.0,
            COUNT_UPDATE_INTERVAL - (time.monotonic() - self.last_attempt_at),
        )


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    config_argument, _ = config_parser.parse_known_args(argv)
    config_values = {}
    if config_argument.config is not None:
        config_path = config_argument.config
        if not config_path.is_absolute():
            config_path = MODEL_ROOT / config_path
        with config_path.open("r", encoding="utf-8") as config_file:
            config_values = json.load(config_file)
        if not isinstance(config_values, dict):
            raise ValueError("Inference JSON config must contain an object.")

    parser = argparse.ArgumentParser(
        description="Run the existing P2PNet checkpoint on video or RTSP frames."
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Optional JSON config; explicit command-line arguments override it.",
    )
    parser.add_argument("--mode", choices=("video", "rtsp"), default="video")
    parser.add_argument(
        "--input",
        type=Path,
        default=MODEL_ROOT / "dataset" / "video" / "park_video.mp4",
        help="Input video (defaults to the project park sample).",
    )
    parser.add_argument(
        "--source",
        help=(
            "RTSP/RTSPS URL; prefer --source-env for credentials to avoid "
            "command-line/process-list exposure."
        ),
    )
    parser.add_argument(
        "--source-env",
        default="P2PNET_RTSP_URL",
        help="Environment variable used for the RTSP URL if --source is omitted.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--csv-output", type=Path)
    parser.add_argument(
        "--checkpoint",
        "--weight",
        dest="checkpoint",
        type=Path,
        default=REPOSITORY / "weights" / "SHTechA.pth",
        help="Existing P2PNet checkpoint; no weights are downloaded or initialized as a fallback.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device (default: CUDA when available, otherwise CPU).",
    )
    parser.add_argument(
        "--backend",
        choices=("pytorch", "onnx"),
        default="pytorch",
        help="Inference backend; ONNX uses the exported fixed-resolution CPU model.",
    )
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=MODEL_ROOT / "outputs" / "onnx" / "p2pnet_best_mae.onnx",
        help="ONNX model used when --backend onnx is selected.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--confidence-threshold", type=float)
    parser.add_argument("--no-duplicate-suppression", action="store_true")
    parser.add_argument("--duplicate-distance", type=float, default=8.0)
    parser.add_argument("--edge-margin", type=int, default=0)
    parser.add_argument("--perspective-suppression", action="store_true")
    parser.add_argument("--track-max-distance", type=float, default=25.0)
    parser.add_argument("--track-max-missed", type=int, default=5)
    parser.add_argument("--temporal-confirmation", type=int, default=2)
    parser.add_argument("--temporal-window", type=int, default=3)
    parser.add_argument("--coordinate-alpha", type=float, default=0.6)
    parser.add_argument("--no-temporal-tracking", action="store_true")
    parser.add_argument("--no-count-smoothing", action="store_true")
    parser.add_argument("--count-ema-alpha", type=float, default=0.3)
    parser.add_argument(
        "--marker-radius",
        type=int,
        default=2,
        help="Head-point marker radius at 1920px frame width (valid range: 1-10).",
    )
    parser.add_argument("--max-long-edge", type=int, default=1024)
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="CPU intra-op threads for PyTorch and ONNX Runtime (default: 2).",
    )
    parser.add_argument("--interop-threads", type=int, default=1)
    parser.add_argument(
        "--opencv-threads",
        type=int,
        default=0,
        help="OpenCV threads; 0 preserves OpenCV's current setting.",
    )
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="Use channels-last tensors on CPU; benchmark before enabling.",
    )
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument(
        "--camera-id",
        help="Camera configuration identifier; defaults to a stable source-derived identifier.",
    )
    parser.add_argument(
        "--zone-config-dir",
        type=Path,
        default=MODEL_ROOT / "configs" / "cameras",
        help="Directory containing camera-specific zone JSON files.",
    )
    parser.add_argument(
        "--hide-zone-overlay",
        action="store_true",
        help="Hide zone annotations while keeping occupancy calculation enabled.",
    )
    parser.add_argument(
        "--interactive-zones",
        action="store_true",
        help="Interactively monitor configured RTSP camera zones.",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=5.0,
        help="Seconds between terminal zone-monitoring records (default: 5).",
    )
    parser.add_argument("--low-max-count", type=int, default=20)
    parser.add_argument("--moderate-max-count", type=int, default=50)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--no-save-video", action="store_true")
    parser.add_argument("--no-save-csv", action="store_true")
    parser.add_argument(
        "--display-width",
        type=int,
        help="Maximum live-window width in pixels; use with --display-height.",
    )
    parser.add_argument(
        "--display-height",
        type=int,
        help="Maximum live-window height in pixels; use with --display-width.",
    )
    parser.add_argument("--reconnect-interval", type=float, default=3.0)
    parser.add_argument("--max-reconnect-attempts", type=int, default=10)
    parser.add_argument("--open-timeout-ms", type=int, default=5000)
    parser.add_argument("--read-timeout-ms", type=int, default=3000)
    parser.add_argument("--recording-fps", type=float, default=15.0)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit for a short smoke test; 0 processes the whole video.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace output video and sidecar files if they already exist.",
    )

    actions = {action.dest: action for action in parser._actions}
    allowed_config_keys = set(actions) - {"help", "config"}
    unknown_keys = set(config_values) - allowed_config_keys
    if unknown_keys:
        raise ValueError(
            "Unknown inference config option(s): "
            + ", ".join(sorted(unknown_keys))
        )
    if "source" in config_values:
        raise ValueError(
            "Do not store an RTSP URL in a config file; use --source-env instead."
        )

    boolean_options = {
        "record",
        "no_display",
        "overwrite",
        "channels_last",
        "no_duplicate_suppression",
        "perspective_suppression",
        "no_temporal_tracking",
        "no_count_smoothing",
        "hide_zone_overlay",
        "interactive_zones",
        "no_save_video",
        "no_save_csv",
    }
    defaults = {}
    for key, value in config_values.items():
        action = actions[key]
        if key in boolean_options:
            if not isinstance(value, bool):
                raise ValueError(
                    "Config option '{}' must be true or false.".format(key)
                )
        elif value is None and key in {
            "output",
            "display_width",
            "display_height",
        }:
            pass
        elif action.type is not None:
            if isinstance(value, bool):
                raise ValueError(
                    "Config option '{}' has an invalid value.".format(key)
                )
            try:
                value = action.type(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Config option '{}' has an invalid value.".format(key)
                ) from error
            if isinstance(value, Path) and not value.is_absolute():
                value = MODEL_ROOT / value
        if action.choices is not None and value not in action.choices:
            raise ValueError(
                "Config option '{}' must be one of {}.".format(
                    key,
                    ", ".join(str(choice) for choice in action.choices),
                )
            )
        defaults[key] = value
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.backend == "onnx" and args.channels_last:
        parser.error("--channels-last cannot be used with the ONNX backend.")
    return args


def status_for_count(count, low_max_count, moderate_max_count):
    if count <= low_max_count:
        return "LOW"
    if count <= moderate_max_count:
        return "MODERATE"
    return "HIGH"


def camera_identifier_for(args, source=None):
    if args.camera_id:
        return args.camera_id
    if args.mode == "rtsp":
        source = source or ""
        parsed = urlsplit(source)
        safe_source = f"{parsed.hostname or ''}:{parsed.port or ''}{parsed.path}"
        digest = hashlib.sha256(safe_source.encode("utf-8")).hexdigest()[:16]
        return f"rtsp-auto-{digest}"
    return f"video:{Path(args.input).resolve()}"


def warn_if_camera_frame_changed(config, frame):
    for warning in check_frame_compatibility(config, frame):
        print(f"WARNING: {warning}")


def seconds_until_zone_update(timestamp, window_start, window_seconds):
    elapsed = max(0.0, float(timestamp) - float(window_start))
    remainder = elapsed % window_seconds
    return window_seconds - remainder if remainder else window_seconds


def load_zone_config_for_source(args, source=None):
    args.camera_id = camera_identifier_for(args, source)
    config_path = find_camera_config_path(
        args.zone_config_dir,
        args.camera_id,
    ) or camera_config_path(args.zone_config_dir, args.camera_id)
    print(f"Camera zone configuration file: {config_path.resolve()}")
    args.zone_config = load_camera_config(args.zone_config_dir, args.camera_id)
    if args.zone_config is None:
        message = (
            f"No saved zone configuration for camera '{args.camera_id}' at "
            f"'{config_path.resolve()}'. Create it with "
            f"`python annotate_zones.py --camera-id \"{args.camera_id}\" "
            "--source <LOCAL_IMAGE_OR_VIDEO>`."
        )
        print(message)
        if getattr(args, "interactive_zones", False):
            raise FileNotFoundError(message)
    else:
        if not args.zone_config["zones"]:
            message = (
                f"Zone configuration '{config_path.resolve()}' for camera "
                f"'{args.camera_id}' contains no zones. Add polygons with "
                "`python annotate_zones.py --camera-id <CAMERA_ID> "
                "--source <LOCAL_IMAGE_OR_VIDEO>`."
            )
            print(message)
            if getattr(args, "interactive_zones", False):
                raise ValueError(message)
            return args.zone_config
        print(
            f"Loaded {len(args.zone_config['zones'])} zone(s) for camera "
            f"'{args.camera_id}'."
        )
        overlaps = zone_overlaps(args.zone_config)
        if overlaps:
            print(
                "WARNING: saved zones overlap; first matching zone in "
                "configuration order receives each prediction: "
                + ", ".join(f"{first} / {second}" for first, second in overlaps)
            )
        if args.zone_config.get("ground_calibration") is None:
            print(
                "WARNING: occupancy uses image-coordinate polygons and P2PNet "
                "head points; ground-level assignment is approximate."
            )
        else:
            print(
                "WARNING: the homography maps estimated person reference points; "
                "P2PNet does not predict footpoints."
            )
    return args.zone_config


def timestamp_for_frame(frame_index, fps):
    total_milliseconds = int(round(frame_index * 1000.0 / fps))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def valid_prediction_points(outputs, threshold, original_size, resized_size):
    points, scores = valid_prediction_points_and_scores(
        outputs,
        threshold,
        original_size,
        resized_size,
    )
    return points


def valid_prediction_points_and_scores(
    outputs,
    threshold,
    original_size,
    resized_size,
):
    scores = torch.softmax(outputs["pred_logits"], dim=-1)[0, :, 1]
    valid_scores = scores[scores >= threshold]
    points = outputs["pred_points"][0][scores >= threshold].detach().cpu().numpy()
    confidences = valid_scores.detach().cpu().numpy()
    if points.size == 0:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    original_width, original_height = original_size
    resized_width, resized_height = resized_size
    points = points.astype(np.float32, copy=True)
    points[:, 0] *= float(original_width) / resized_width
    points[:, 1] *= float(original_height) / resized_height
    valid = (
        np.isfinite(points).all(axis=1)
        & (points[:, 0] >= 0)
        & (points[:, 0] < original_width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < original_height)
    )
    return points[valid], confidences[valid]


def device_summary(device):
    summary = {
        "inference_device": str(device),
        "cpu_intra_op_threads": torch.get_num_threads(),
        "cpu_inter_op_threads": torch.get_num_interop_threads(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        summary.update({
            "gpu_name": properties.name,
            "gpu_memory_total_mb": properties.total_memory / (1024 ** 2),
            "gpu_memory_allocated_mb": (
                torch.cuda.memory_allocated(device) / (1024 ** 2)
            ),
            "gpu_memory_reserved_mb": (
                torch.cuda.memory_reserved(device) / (1024 ** 2)
            ),
        })
    else:
        summary.update({
            "gpu_name": None,
            "gpu_memory_total_mb": None,
            "gpu_memory_allocated_mb": None,
            "gpu_memory_reserved_mb": None,
        })
    return summary


def print_device_summary(device):
    summary = device_summary(device)
    print(f"Selected inference device: {summary['inference_device']}")
    print(
        "PyTorch CPU threads: "
        f"intra-op={summary['cpu_intra_op_threads']}, "
        f"inter-op={summary['cpu_inter_op_threads']}"
    )
    if device.type == "cuda":
        print(
            f"GPU: {summary['gpu_name']}; memory allocated/reserved/total: "
            f"{summary['gpu_memory_allocated_mb']:.1f}/"
            f"{summary['gpu_memory_reserved_mb']:.1f}/"
            f"{summary['gpu_memory_total_mb']:.1f} MiB"
        )
    else:
        print("GPU: unavailable (CPU inference); GPU memory: unavailable")


def print_runtime_summary(checkpoint_path, device, args=None):
    cuda_runtime = torch.version.cuda if torch.cuda.is_available() else None
    print(f"Python version: {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA availability: {torch.cuda.is_available()}")
    print(f"PyTorch CUDA runtime: {cuda_runtime or 'not available'}")
    if device.type == "cuda":
        print(
            "GPU device: "
            f"{torch.cuda.get_device_name(device)}"
        )
    else:
        print("GPU device: unavailable")
    print(f"Selected inference device: {device}")
    print(f"Checkpoint path: {checkpoint_path}")
    if args is not None:
        print(
            "Post-processing: "
            f"confidence={getattr(args, 'confidence_threshold', None) or args.threshold}, "
            f"frame_skip={args.frame_skip}, "
            f"max_long_edge={args.max_long_edge}, "
            f"intra_threads={args.threads}, "
            f"interop_threads={args.interop_threads}"
        )


def prepare_frame_tensor(frame, max_long_edge, device):
    original_rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    original_width, original_height = original_rgb.size
    resized_width, resized_height = resize_dimensions(
        original_width,
        original_height,
        max_long_edge,
    )
    if original_rgb.size != (resized_width, resized_height):
        prepared = original_rgb.resize(
            (resized_width, resized_height),
            Image.BILINEAR,
        )
    else:
        prepared = original_rgb
    samples = image_tensor(prepared).unsqueeze(0).to(device)
    return (
        samples,
        (original_width, original_height),
        (resized_width, resized_height),
    )


def prepare_and_infer(
    frame,
    model,
    threshold,
    max_long_edge,
    postprocessor=None,
    stage_timings=None,
):
    preprocessing_started = time.perf_counter()
    if isinstance(model, OnnxRuntimeModel):
        device = model.device
    else:
        device = next(model.parameters()).device
    samples, original_size, resized_size = prepare_frame_tensor(
        frame,
        max_long_edge,
        device,
    )
    original_width, original_height = original_size
    if (
        not isinstance(model, OnnxRuntimeModel)
        and samples.device.type == "cpu"
        and next(model.parameters()).is_contiguous(memory_format=torch.channels_last)
    ):
        samples = samples.contiguous(memory_format=torch.channels_last)
    preprocessing_ms = (time.perf_counter() - preprocessing_started) * 1000.0
    if device.type == "cuda":
        inference_started = torch.cuda.Event(enable_timing=True)
        inference_finished = torch.cuda.Event(enable_timing=True)
        inference_started.record()
    else:
        inference_started = time.perf_counter()
    with torch.inference_mode():
        outputs = model(samples)
    if device.type == "cuda":
        inference_finished.record()
    else:
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
    postprocessing_started = time.perf_counter()
    points, scores = valid_prediction_points_and_scores(
        outputs,
        threshold if postprocessor is None else 0.0,
        original_size,
        resized_size,
    )
    if postprocessor is not None:
        result = postprocessor.process(
            points,
            scores,
            original_width,
            original_height,
        )
        points = result["points"]
    inference_ms = (
        inference_started.elapsed_time(inference_finished)
        if device.type == "cuda"
        else inference_ms
    )
    postprocessing_ms = (time.perf_counter() - postprocessing_started) * 1000.0
    tracking_ms = (
        postprocessor.last_tracking_ms
        if postprocessor is not None
        else 0.0
    )
    if stage_timings is not None:
        stage_timings["model_postprocessing_ms"] = max(
            0.0,
            postprocessing_ms - tracking_ms,
        )
        stage_timings["tracking_ms"] = tracking_ms
    return points, inference_ms, preprocessing_ms, postprocessing_ms


def available_display_bounds():
    try:
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            width = int(user32.GetSystemMetrics(0))
            height = int(user32.GetSystemMetrics(1))
            if width > 0 and height > 0:
                return max(1, int(width * 0.9)), max(1, int(height * 0.85))
    except (AttributeError, OSError):
        pass
    return 1280, 720


def automatic_display_size(frame_width, frame_height):
    max_width, max_height = available_display_bounds()
    scale = min(1.0, max_width / frame_width, max_height / frame_height)
    return max(1, round(frame_width * scale)), max(1, round(frame_height * scale))


def fit_frame_to_display(frame, display_size):
    display_width, display_height = display_size
    if display_width < 1 or display_height < 1:
        raise ValueError("Display dimensions must be positive.")
    frame_height, frame_width = frame.shape[:2]
    scale = min(display_width / frame_width, display_height / frame_height)
    resized_width = max(1, min(display_width, round(frame_width * scale)))
    resized_height = max(1, min(display_height, round(frame_height * scale)))
    offset_x = (display_width - resized_width) // 2
    offset_y = (display_height - resized_height) // 2
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    canvas_shape = (display_height, display_width) + frame.shape[2:]
    canvas = np.zeros(canvas_shape, dtype=frame.dtype)
    canvas[
        offset_y : offset_y + resized_height,
        offset_x : offset_x + resized_width,
    ] = resized
    transform = (
        resized_width / frame_width,
        resized_height / frame_height,
        offset_x,
        offset_y,
        resized_width,
        resized_height,
    )
    return canvas, transform


def map_points_to_display(points, transform):
    scale_x, scale_y, offset_x, offset_y, resized_width, resized_height = transform
    display_points = np.asarray(points, dtype=np.float32).copy()
    if display_points.size:
        display_points[:, 0] = (
            (display_points[:, 0] + 0.5) * scale_x - 0.5 + offset_x
        )
        display_points[:, 1] = (
            (display_points[:, 1] + 0.5) * scale_y - 0.5 + offset_y
        )
        np.clip(
            display_points[:, 0],
            offset_x,
            offset_x + resized_width - 1,
            out=display_points[:, 0],
        )
        np.clip(
            display_points[:, 1],
            offset_y,
            offset_y + resized_height - 1,
            out=display_points[:, 1],
        )
    return display_points


def live_window_size(window_name, fallback_size):
    if hasattr(cv2, "getWindowImageRect"):
        try:
            _, _, width, height = cv2.getWindowImageRect(window_name)
            if width >= 64 and height >= 64:
                return width, height
        except cv2.error:
            pass
    return fallback_size


def resolve_rtsp_source(args):
    source = args.source
    if not source:
        source = os.environ.get(args.source_env)
    if not source:
        raise ValueError(
            "RTSP mode requires --source or an RTSP URL in the "
            f"{args.source_env} environment variable."
        )
    try:
        parsed = urlsplit(source)
        port = parsed.port
    except ValueError as error:
        raise ValueError("RTSP URL has an invalid port or format.") from error
    if (
        parsed.scheme.lower() not in {"rtsp", "rtsps"}
        or not parsed.hostname
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("RTSP source must be a valid rtsp:// or rtsps:// URL.")
    return source


def validate_display_environment():
    if not hasattr(cv2, "namedWindow") or not hasattr(cv2, "imshow"):
        raise RuntimeError(
            "This OpenCV build does not provide GUI display functions. "
            "Install the project's GUI-enabled opencv-python dependency."
        )
    framework = (
        cv2.currentUIFramework()
        if hasattr(cv2, "currentUIFramework")
        else None
    )
    if framework == "":
        raise RuntimeError(
            "OpenCV has no active GUI backend; this build cannot create a video window."
        )
    if not os.environ.get("DISPLAY"):
        raise RuntimeError(
            "RTSP display requested, but DISPLAY is unset. Open a terminal in the "
            "local Ubuntu desktop session (X11/XWayland) or pass --no-display. "
            "X11 forwarding is not configured by this application."
        )


def _is_valid_rtsp_frame(frame):
    return (
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.shape[0] > 0
        and frame.shape[1] > 0
    )


class LatestFrameReader:
    """Keep only the newest decoded frame; inference never accumulates a backlog."""

    def __init__(
        self,
        source,
        reconnect_interval,
        max_reconnect_attempts,
        open_timeout_ms,
        read_timeout_ms,
        capture_factory=None,
    ):
        self._source = source
        self._reconnect_interval = reconnect_interval
        self._max_reconnect_attempts = max_reconnect_attempts
        self._open_timeout_ms = open_timeout_ms
        self._read_timeout_ms = read_timeout_ms
        self._capture_factory = capture_factory or self._open_capture
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._read_loop,
            name="p2pnet-rtsp-reader",
            daemon=True,
        )
        self._frame = None
        self._frame_timestamp = None
        self._sequence = 0
        self._status = "CONNECTING"
        self._finished = False
        self._failure_reason = None
        self._last_capture_failure = None
        self._reconnection_attempts = 0
        self._source_fps = 0.0
        self._source_frame_size = None

    def _open_capture(self, source, backend, parameters):
        return cv2.VideoCapture(source, backend, parameters)

    def start(self):
        self._thread.start()

    def get_latest(self, after_sequence, timeout=0.1):
        with self._condition:
            self._condition.wait_for(
                lambda: self._sequence > after_sequence or self._finished,
                timeout=timeout,
            )
            frame = None
            timestamp = None
            if self._sequence > after_sequence and self._frame is not None:
                frame = self._frame.copy()
                timestamp = self._frame_timestamp
            return (
                self._sequence,
                frame,
                timestamp,
                self._status,
                self._finished,
                self._failure_reason,
            )

    @property
    def reconnection_attempts(self):
        with self._condition:
            return self._reconnection_attempts

    @property
    def source_fps(self):
        with self._condition:
            return self._source_fps

    @property
    def source_frame_size(self):
        with self._condition:
            return self._source_frame_size

    def stop(self):
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        timeout = (
            self._open_timeout_ms + self._read_timeout_ms
        ) / 1000.0 + self._reconnect_interval + 2.0
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def _set_status(self, status):
        with self._condition:
            self._status = status
            self._condition.notify_all()

    def _record_capture_failure(self, reason):
        with self._condition:
            self._last_capture_failure = reason
            self._status = "RECONNECTING"
            self._condition.notify_all()

    def _read_loop(self):
        connection_attempted = False
        try:
            while not self._stop_event.is_set():
                if connection_attempted:
                    with self._condition:
                        if (
                            self._reconnection_attempts
                            >= self._max_reconnect_attempts
                        ):
                            self._status = "DISCONNECTED"
                            details = self._last_capture_failure or (
                                "the stream did not produce a usable frame"
                            )
                            self._failure_reason = (
                                "RTSP connection/decode failed after "
                                f"{self._reconnection_attempts} reconnection "
                                "attempts: "
                                f"{details} Check the URL, percent-encoded "
                                "credentials, camera availability, and stream "
                                "codec. The source URL was not logged."
                            )
                            self._finished = True
                            self._condition.notify_all()
                            return
                        self._reconnection_attempts += 1
                        self._status = "RECONNECTING"
                        self._condition.notify_all()
                    if self._stop_event.wait(self._reconnect_interval):
                        break

                connection_attempted = True
                capture = None
                try:
                    parameters = [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                        self._open_timeout_ms,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                        self._read_timeout_ms,
                    ]
                    capture = self._capture_factory(
                        self._source,
                        cv2.CAP_FFMPEG,
                        parameters,
                    )
                    if not capture.isOpened():
                        self._record_capture_failure(
                            "FFmpeg could not open the RTSP stream."
                        )
                        continue

                    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
                    with self._condition:
                        if math.isfinite(reported_fps) and reported_fps > 0:
                            self._source_fps = reported_fps
                        self._last_capture_failure = None
                        self._status = "CONNECTED"
                        self._condition.notify_all()

                    while not self._stop_event.is_set():
                        ok, frame = capture.read()
                        if not ok:
                            self._record_capture_failure(
                                "FFmpeg read timed out or the stream stopped."
                            )
                            break
                        if not _is_valid_rtsp_frame(frame):
                            self._record_capture_failure(
                                "FFmpeg returned an empty, corrupt, or unsupported "
                                "frame (expected 8-bit, three-channel video)."
                            )
                            break
                        with self._condition:
                            self._sequence += 1
                            self._frame = frame.copy()
                            self._source_frame_size = (
                                int(frame.shape[1]),
                                int(frame.shape[0]),
                            )
                            self._frame_timestamp = time.time()
                            self._status = "CONNECTED"
                            self._condition.notify_all()
                except Exception as error:
                    self._record_capture_failure(
                        "OpenCV/FFmpeg capture raised {}. The source URL was not "
                        "logged.".format(type(error).__name__)
                    )
                finally:
                    if capture is not None:
                        try:
                            capture.release()
                        except Exception as error:
                            self._record_capture_failure(
                                "Capture cleanup raised {}.".format(
                                    type(error).__name__
                                )
                            )
        finally:
            with self._condition:
                if self._stop_event.is_set():
                    self._status = "STOPPED"
                elif not self._finished:
                    self._status = "DISCONNECTED"
                self._finished = True
                self._condition.notify_all()


def draw_head_points(frame, points, marker_radius=2):
    height, width = frame.shape[:2]
    if not isinstance(marker_radius, int) or not 1 <= marker_radius <= 10:
        raise ValueError("Head-point marker radius must be an integer from 1 to 10.")
    radius = max(1, int(round(marker_radius * width / 1920.0)))
    for x, y_point in points:
        center = (
            int(np.clip(round(float(x)), 0, width - 1)),
            int(np.clip(round(float(y_point)), 0, height - 1)),
        )
        cv2.circle(frame, center, radius + 2, (0, 0, 0), 1, cv2.LINE_8)
        cv2.circle(frame, center, radius + 1, (255, 255, 255), 1, cv2.LINE_8)
        cv2.circle(frame, center, radius, (0, 0, 255), -1, cv2.LINE_8)


def draw_zone_overlay(
    frame,
    config,
    published_counts,
    last_update,
    seconds_until_update,
):
    height, width = frame.shape[:2]
    zone_counts = (
        published_counts["zone_counts"]
        if published_counts is not None
        else {zone["name"]: 0 for zone in config["zones"]}
    )
    details = occupancy_details(zone_counts, config)
    colors = (
        (40, 220, 40),
        (255, 170, 30),
        (220, 80, 240),
        (30, 210, 230),
        (255, 90, 90),
        (180, 220, 255),
    )
    for index, zone in enumerate(config["zones"]):
        color = colors[index % len(colors)]
        polygon = np.asarray(
            [
                (round(x * width), round(y * height))
                for x, y in zone["polygon"]
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [polygon], True, color, 2, cv2.LINE_AA)
        center = np.mean(polygon, axis=0).astype(int)
        info = details[zone["name"]]
        label = (
            f"{zone['name']}: {info['count']}/{info['capacity']} "
            f"({info['percentage']:.0f}%) {info['status']}"
        )
        anchor = (int(np.clip(center[0], 0, max(0, width - 1))), int(np.clip(center[1], 0, max(0, height - 1))))
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
        left = min(max(0, anchor[0]), max(0, width - text_size[0] - 8))
        top = min(max(20, anchor[1]), max(20, height - 8))
        cv2.rectangle(frame, (left, top - 20), (min(width - 1, left + text_size[0] + 8), top + 5), (20, 20, 20), -1)
        cv2.putText(frame, label, (left + 4, top), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    for exclusion in config.get("exclusion_regions", []):
        polygon = np.asarray(
            [
                (round(x * width), round(y * height))
                for x, y in exclusion["polygon"]
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [polygon], True, (0, 0, 255), 2, cv2.LINE_AA)
    if config.get("floor_boundary") is not None:
        polygon = np.asarray(
            [
                (round(x * width), round(y * height))
                for x, y in config["floor_boundary"]
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [polygon], True, (255, 255, 0), 2, cv2.LINE_AA)

    total = published_counts["total"] if published_counts is not None else 0
    update_label = last_update or "waiting for first window"
    text = (
        f"ZONE TOTAL: {total}  |  UPDATED: {update_label}  |  "
        f"NEXT 4s UPDATE: {seconds_until_update:.1f}s"
    )
    scale = max(0.42, min(0.68, width / 1600.0))
    origin = (8, max(20, height - 14))
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    if config.get("ground_calibration") is None:
        cv2.putText(
            frame,
            "IMAGE-COORDINATE APPROXIMATION (NO GROUND CALIBRATION)",
            (8, max(18, height - 40)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.4, scale * 0.8),
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )


def draw_overlay(
    frame,
    points,
    frame_number,
    timestamp,
    status,
    marker_radius=2,
    marker_points=None,
    display_count=None,
    next_update_in=None,
):
    height, width = frame.shape[:2]
    scale = max(0.35, min(0.65, width / 1000.0 * 0.58))
    line_height = max(22, int(30 * scale / 0.58))
    panel_width = min(width, max(320, int(width * 0.48)))
    lines = [
        ("SAFE LENS AI - CROWD COUNTING", (255, 255, 255), 1),
        (
            "CROWD COUNT: "
            + str(len(points) if display_count is None else display_count),
            (0, 230, 255),
            2,
        ),
        (f"FRAME NUMBER: {frame_number}", (255, 255, 255), 1),
        (f"TIMESTAMP: {timestamp}", (255, 255, 255), 1),
        (f"STATUS: {status} (DEMO ONLY)", (120, 255, 120), 1),
    ]
    if next_update_in is not None:
        lines.append(
            (f"NEXT COUNT UPDATE: {next_update_in:.1f}s", (255, 255, 255), 1)
        )
    panel_height = min(height, line_height * len(lines) + 14)

    panel = frame[:panel_height, :panel_width]
    shade = panel.copy()
    cv2.rectangle(shade, (0, 0), (panel_width, panel_height), (20, 20, 20), -1)
    cv2.addWeighted(shade, 0.72, panel, 0.28, 0, panel)

    margin_x = max(8, int(14 * scale / 0.58))
    y = max(18, int(24 * scale / 0.58))
    for text, color, thickness in lines:
        cv2.putText(
            frame,
            text,
            (margin_x, min(y, height - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y += line_height

    draw_head_points(
        frame,
        points if marker_points is None else marker_points,
        marker_radius,
    )


def draw_live_overlay(
    frame,
    points,
    camera_status,
    frame_number,
    timestamp,
    inference_ms,
    processing_fps,
    crowd_status,
    performance=None,
    marker_radius=2,
    marker_points=None,
    display_count=None,
    next_update_in=None,
):
    height, width = frame.shape[:2]
    scale = max(0.35, min(0.65, width / 1000.0 * 0.58))
    line_height = max(22, int(29 * scale / 0.58))
    panel_width = min(width, max(360, int(width * 0.55)))
    status_color = (
        (90, 230, 90)
        if camera_status == "CONNECTED"
        else (0, 180, 255)
        if camera_status in {"CONNECTING", "RECONNECTING"}
        else (80, 80, 255)
    )
    performance = performance or {}
    lines = [
        ("SAFE LENS AI - LIVE CROWD MONITORING", (255, 255, 255), 1),
        (
            "CROWD COUNT: "
            + str(len(points) if display_count is None else display_count),
            (0, 230, 255),
            2,
        ),
        (f"CAMERA STATUS: {camera_status}", status_color, 1),
        (f"FRAME NUMBER: {frame_number}", (255, 255, 255), 1),
        (f"STREAM TIMESTAMP: {timestamp}", (255, 255, 255), 1),
        (
            f"INFERENCE: {inference_ms:.1f} ms "
            f"(avg {performance.get('inference_ms', inference_ms):.1f} ms)",
            (255, 255, 255),
            1,
        ),
        (
            f"PRE/POST: {performance.get('preprocessing_ms', 0.0):.1f}/"
            f"{performance.get('postprocessing_ms', 0.0):.1f} ms",
            (255, 255, 255),
            1,
        ),
        (
            f"INFERENCE FPS: {performance.get('inference_fps', 0.0):.2f}",
            (255, 255, 255),
            1,
        ),
        (
            f"SUSTAINED INFERENCE FPS: {performance.get('inference_throughput_fps', 0.0):.2f}",
            (255, 255, 255),
            1,
        ),
        (
            f"PROCESSING FPS: {performance.get('processing_fps', processing_fps):.2f}",
            (255, 255, 255),
            1,
        ),
        (
            f"DISPLAY FPS: {performance.get('display_fps', 0.0):.2f}",
            (255, 255, 255),
            1,
        ),
        (
            f"END-TO-END LATENCY: {performance.get('end_to_end_latency_ms', 0.0):.1f} ms",
            (255, 255, 255),
            1,
        ),
        (
            f"DISPLAY: {performance.get('display_ms', 0.0):.1f} ms",
            (255, 255, 255),
            1,
        ),
        (
            f"CPU: {performance.get('cpu_percent', 0.0):.0f}%  "
            f"RAM: {performance.get('memory_mb', 0.0):.0f} MiB",
            (255, 255, 255),
            1,
        ),
        (
            f"PROCESSED FRAMES: {performance.get('processed_frames', 0)}",
            (255, 255, 255),
            1,
        ),
        (f"CROWD STATUS: {crowd_status} (DEMO ONLY)", (120, 255, 120), 1),
    ]
    if next_update_in is not None:
        lines.append(
            (f"NEXT COUNT UPDATE: {next_update_in:.1f}s", (255, 255, 255), 1)
        )
    panel_height = min(height, line_height * len(lines) + 16)
    panel = frame[:panel_height, :panel_width]
    shade = panel.copy()
    cv2.rectangle(shade, (0, 0), (panel_width, panel_height), (20, 20, 20), -1)
    cv2.addWeighted(shade, 0.72, panel, 0.28, 0, panel)

    margin_x = max(8, int(14 * scale / 0.58))
    y = max(18, int(23 * scale / 0.58))
    for text, color, thickness in lines:
        cv2.putText(
            frame,
            text,
            (margin_x, min(y, height - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y += line_height
    draw_head_points(
        frame,
        points if marker_points is None else marker_points,
        marker_radius,
    )


def build_postprocessor(args):
    config_path = MODEL_ROOT / "configs" / "postprocessing_cpu.yaml"
    config = {}
    if config_path.is_file():
        import yaml

        with config_path.open("r", encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Post-processing configuration must be a mapping: {config_path}")
        config.update(loaded.get("postprocessing", {}))
        performance = loaded.get("performance", {})
        if args.frame_skip == 1 and "frame_skip" in performance:
            args.frame_skip = int(performance["frame_skip"])
        if args.max_long_edge == 1024 and "inference_width" in performance:
            args.max_long_edge = int(performance["inference_width"])

    confidence_threshold = (
        args.confidence_threshold
        if args.confidence_threshold is not None
        else args.threshold
    )
    config.update({
        "confidence_threshold": confidence_threshold,
        "duplicate_suppression": (
            not args.no_duplicate_suppression
            if "duplicate_suppression" not in config
            else bool(config["duplicate_suppression"])
            and not args.no_duplicate_suppression
        ),
        "duplicate_distance": args.duplicate_distance,
        "edge_margin": args.edge_margin,
        "perspective_suppression": args.perspective_suppression,
        "temporal_tracking": (
            not args.no_temporal_tracking
            if "temporal_tracking" not in config
            else bool(config["temporal_tracking"])
            and not args.no_temporal_tracking
        ),
        "temporal_confirmation": args.temporal_confirmation,
        "temporal_window": args.temporal_window,
        "coordinate_alpha": args.coordinate_alpha,
        "track_max_distance": args.track_max_distance,
        "track_max_missed": args.track_max_missed,
        "count_smoothing": (
            not args.no_count_smoothing
            if "count_smoothing" not in config
            else bool(config["count_smoothing"])
            and not args.no_count_smoothing
        ),
        "count_ema_alpha": args.count_ema_alpha,
    })
    return DetectionPostProcessor(config)


def load_model(
    checkpoint_path,
    device,
    output_fn=print,
    backend="pytorch",
    onnx_model_path=None,
    threads=2,
):
    if backend == "onnx":
        if device.type != "cpu":
            raise ValueError("The ONNX Runtime backend currently supports CPU only.")
        if onnx_model_path is None:
            onnx_model_path = (
                MODEL_ROOT / "outputs" / "onnx" / "p2pnet_best_mae.onnx"
            )
        model = OnnxRuntimeModel(
            onnx_model_path,
            checkpoint_path,
            threads=threads,
        )
        output_fn(
            "ONNX Runtime loading status: CPUExecutionProvider, "
            f"intra-op threads={threads}, graph optimizations=all"
        )
        return model
    if backend != "pytorch":
        raise ValueError(f"Unsupported inference backend: {backend}")

    model_args = SimpleNamespace(backbone="vgg16_bn", row=2, line=2)
    model = build_model(model_args, training=False)
    try:
        checkpoint = torch.load(
            str(checkpoint_path),
            map_location="cpu",
            weights_only=True,
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        EOFError,
        pickle.UnpicklingError,
    ) as error:
        raise RuntimeError(
            f"Could not load P2PNet checkpoint '{checkpoint_path}': {error}"
        ) from error

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"Unsupported checkpoint format in '{checkpoint_path}': "
            f"expected a state-dict or a mapping containing 'model', "
            f"got {type(checkpoint).__name__}."
        )
    state_dict = checkpoint.get("model", checkpoint)
    if not isinstance(state_dict, dict):
        raise RuntimeError(
            f"Unsupported model state in '{checkpoint_path}': "
            f"expected a state-dict, got {type(state_dict).__name__}."
        )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_path}' is not compatible with the "
            f"existing P2PNet architecture: {error}"
        ) from error
    model.to(device)
    model.eval()
    output_fn("Checkpoint loading status: loaded successfully with strict=True")
    return model


def ffmpeg_backend_available():
    registry = getattr(cv2, "videoio_registry", None)
    if registry is None:
        return False
    return registry.hasBackend(cv2.CAP_FFMPEG)


def _temporary_path(path, tag):
    return path.with_name(f"{path.stem}.{tag}{path.suffix}")


def rtsp_output_paths(output_dir, output_path, overwrite):
    csv_path = output_dir / "rtsp_frame_counts.csv"
    summary_path = output_dir / "rtsp_video_summary.json"
    final_paths = [csv_path, summary_path]
    if output_path is not None:
        final_paths.append(output_path)

    if overwrite or not any(path.exists() for path in final_paths):
        return csv_path, summary_path, output_path

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = 0
    while True:
        run_tag = timestamp if suffix == 0 else f"{timestamp}_{suffix}"
        run_csv_path = output_dir / f"rtsp_frame_counts_{run_tag}.csv"
        run_summary_path = output_dir / f"rtsp_video_summary_{run_tag}.json"
        run_output_path = (
            output_path.with_name(
                f"{output_path.stem}_{run_tag}{output_path.suffix}"
            )
            if output_path is not None
            else None
        )
        candidates = [run_csv_path, run_summary_path]
        if run_output_path is not None:
            candidates.append(run_output_path)
        if not any(path.exists() for path in candidates):
            return run_csv_path, run_summary_path, run_output_path
        suffix += 1


def run_rtsp(args, model, source, capture_factory=None):
    if not ffmpeg_backend_available():
        raise RuntimeError(
            "RTSP mode requires OpenCV built with the FFmpeg video backend."
        )
    if not hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC") or not hasattr(
        cv2, "CAP_PROP_READ_TIMEOUT_MSEC"
    ):
        raise RuntimeError(
            "This OpenCV version lacks bounded FFmpeg open/read timeouts. "
            "Upgrade OpenCV to use RTSP mode safely."
        )

    output_dir = MODEL_ROOT / "outputs" / "rtsp"
    output_path = None
    if args.record:
        output_path = (
            args.output.resolve()
            if args.output is not None
            else output_dir / "rtsp_crowd_count_output.mp4"
        )
    if args.record and output_path.suffix.lower() != ".mp4":
        raise ValueError("RTSP recording output must use the .mp4 extension.")
    if not args.record and args.output is not None:
        raise ValueError("--output in RTSP mode requires --record.")

    output_dir.mkdir(parents=True, exist_ok=True)
    original_paths = [
        output_dir / "rtsp_frame_counts.csv",
        output_dir / "rtsp_video_summary.json",
    ]
    if output_path is not None:
        original_paths.append(output_path)
    has_existing_results = any(path.exists() for path in original_paths)
    csv_path, summary_path, output_path = rtsp_output_paths(
        output_dir,
        output_path,
        args.overwrite,
    )
    if has_existing_results and not args.overwrite:
        print(
            "Existing RTSP results were preserved. Saving this run to new "
            "timestamped output paths."
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if save_csv:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
    tag = f"{os.getpid()}.{time.time_ns()}.partial"
    temporary_csv = _temporary_path(csv_path, tag)
    temporary_summary = _temporary_path(summary_path, tag)
    temporary_video = (
        _temporary_path(output_path, tag) if output_path is not None else None
    )
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
    )

    reader = LatestFrameReader(
        source,
        args.reconnect_interval,
        args.max_reconnect_attempts,
        args.open_timeout_ms,
        args.read_timeout_ms,
        capture_factory=capture_factory,
    )
    writer = None
    recording_started = False
    recording_size = None
    count_stats = RunningStats()
    inference_stats = RunningStats()
    preprocessing_stats = RunningStats()
    postprocessing_stats = RunningStats()
    processing_stats = RunningStats()
    end_to_end_latency_stats = RunningStats()
    display_stats = RunningStats()
    cpu_stats = RunningStats()
    rolling_performance = RollingPerformance()
    resource_monitor = ProcessResourceMonitor()
    latest_resources = {
        "cpu_percent": 0.0,
        "memory_mb": 0.0,
        "peak_memory_mb": 0.0,
    }
    processed_frames = 0
    last_sequence = 0
    count_update_timer = CountUpdateTimer()
    last_count = None
    last_frame = None
    last_frame_number = 0
    last_points = np.empty((0, 2), dtype=np.float32)
    last_tracked_points = np.empty((0, 2), dtype=np.float32)
    last_tracker_sequence = 0
    last_timestamp = "--"
    last_inference_ms = 0.0
    last_preprocessing_ms = 0.0
    last_postprocessing_ms = 0.0
    last_processing_fps = 0.0
    last_display_ms = 0.0
    last_end_to_end_latency_ms = 0.0
    last_performance = rolling_performance.snapshot()
    postprocessor = getattr(args, "postprocessor", None)
    last_camera_status = "CONNECTING"
    zone_config = getattr(args, "zone_config", None)
    zone_aggregator = None
    zone_assigner = ZoneAssigner(zone_config) if zone_config is not None else None
    last_zone_publication = None
    last_zone_update = None
    zone_occupancy_updates = []
    zone_checked_size = None
    display_size = None
    display_window_created = False
    failure_reason = None
    first_frame_logged = False
    started = time.monotonic()
    interrupted = False
    completed = False
    if zone_config is not None:
        zone_aggregator = AsyncWindowMedianAggregator(
            [zone["name"] for zone in zone_config["zones"]],
            DEFAULT_WINDOW_SECONDS,
            start_time=started,
        )

    def update_zone_publication(publication):
        nonlocal last_zone_publication, last_zone_update
        if publication is not None:
            last_zone_publication = publication
            last_zone_update = datetime.now().astimezone().strftime("%H:%M:%S")
            zone_occupancy_updates.append({
                "updated_at": last_zone_update,
                "zone_counts": publication["zone_counts"],
                "total": publication["total"],
                "sample_count": publication["sample_count"],
            })

    def initialize_recording(frame):
        nonlocal writer, recording_size, recording_started
        if output_path is None:
            return
        frame_size = (frame.shape[1], frame.shape[0])
        if recording_size is None:
            recording_fps = (
                reader.source_fps
                if reader.source_fps > 0
                else args.recording_fps
            )
            writer = cv2.VideoWriter(
                str(temporary_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                recording_fps,
                frame_size,
            )
            if not writer.isOpened():
                writer.release()
                writer = None
                raise RuntimeError(
                    f"OpenCV could not create RTSP recording "
                    f"'{output_path}'. Check the output path "
                    "and MP4 codec support."
                )
            recording_size = frame_size
            recording_started = True
        elif frame_size != recording_size:
            raise RuntimeError(
                "RTSP frame dimensions changed during recording; "
                "stopping to avoid a corrupt output video."
            )

    reader.start()
    try:
        with temporary_csv.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "frame_number",
                    "stream_timestamp",
                    "estimated_crowd_count",
                    "predicted_head_point_count",
                    "preprocessing_time_ms",
                    "inference_time_ms",
                    "postprocessing_time_ms",
                    "total_processing_time_ms",
                    "inference_fps",
                    "inference_throughput_fps",
                    "processing_fps",
                    "display_fps",
                    "end_to_end_latency_ms",
                    "cpu_percent",
                    "memory_mb",
                    "camera_connection_status",
                    "zone_occupancy_json",
                    "total_occupancy",
                    "published_zone_occupancy_json",
                    "published_total_occupancy",
                    "occupancy_window_published",
                ],
            )
            csv_writer.writeheader()
            try:
                while True:
                    elapsed = time.monotonic() - started
                    if args.duration > 0 and elapsed >= args.duration:
                        break
                    if args.max_frames and processed_frames >= args.max_frames:
                        break
                    zone_published_this_frame = False

                    (
                        sequence,
                        frame,
                        captured_at,
                        camera_status,
                        reader_finished,
                        failure_reason,
                    ) = reader.get_latest(last_sequence, timeout=0.05)
                    if zone_aggregator is not None:
                        zone_publication = zone_aggregator.last_published
                        if zone_publication != last_zone_publication:
                            update_zone_publication(zone_publication)
                            zone_published_this_frame = zone_publication is not None
                    else:
                        zone_publication = None
                    if sequence > last_sequence:
                        last_sequence = sequence
                    last_camera_status = camera_status

                    new_frame = (
                        frame is not None and sequence > last_tracker_sequence
                    )
                    selected = new_frame and count_update_timer.is_due()
                    current_points = []
                    inference_succeeded = False
                    zone_counts = None
                    if new_frame:
                        processing_started = time.perf_counter()
                        last_frame_number = sequence
                        last_timestamp = datetime.fromtimestamp(
                            captured_at
                        ).astimezone().isoformat(timespec="milliseconds")
                        last_frame = frame.copy()
                        skipped_sequences = sequence - last_tracker_sequence
                        if selected:
                            if postprocessor is not None and skipped_sequences > 1:
                                postprocessor.advance(skipped_sequences - 1)
                        else:
                            if postprocessor is not None:
                                postprocessor.advance(skipped_sequences)
                            last_tracked_points = np.empty(
                                (0, 2),
                                dtype=np.float32,
                            )
                        last_tracker_sequence = sequence
                    if selected:
                        if zone_config is not None and zone_checked_size != frame.shape[:2]:
                            warn_if_camera_frame_changed(zone_config, frame)
                            zone_checked_size = frame.shape[:2]
                        if not first_frame_logged:
                            source_fps = reader.source_fps
                            fps_text = (
                                "{:.2f} FPS".format(source_fps)
                                if source_fps > 0
                                else "FPS unavailable"
                            )
                            print(
                                "RTSP stream decoded: "
                                f"{frame.shape[1]}x{frame.shape[0]}, {fps_text}."
                            )
                            first_frame_logged = True
                        try:
                            (
                                last_points,
                                last_inference_ms,
                                last_preprocessing_ms,
                                last_postprocessing_ms,
                            ) = prepare_and_infer(
                                frame,
                                model,
                                args.threshold,
                                args.max_long_edge,
                                getattr(args, "postprocessor", None),
                            )
                        except (
                            RuntimeError,
                            ValueError,
                            TypeError,
                            IndexError,
                            cv2.error,
                        ) as error:
                            print(
                                f"Inference failed for RTSP frame {sequence} "
                                f"({type(error).__name__}); keeping the last count."
                            )
                        else:
                            inference_succeeded = True
                            current_points = last_points
                            last_count = len(last_points)
                            last_tracked_points = getattr(
                                postprocessor,
                                "tracked_points",
                                last_points,
                            )
                            last_end_to_end_latency_ms = max(
                                0.0,
                                (time.time() - captured_at) * 1000.0,
                            )
                            if zone_config is not None:
                                zone_counts = zone_assigner.assign(
                                    last_points,
                                    frame.shape[1],
                                    frame.shape[0],
                                    frame=frame,
                                )
                                zone_aggregator.submit(
                                    zone_counts,
                                    time.monotonic(),
                                )
                    if new_frame:
                        frame_number = sequence
                        crowd_status = (
                            status_for_count(
                                last_count,
                                args.low_max_count,
                                args.moderate_max_count,
                            )
                            if last_count is not None
                            else "WAITING FOR COUNT"
                        )
                        draw_live_overlay(
                            frame,
                            current_points,
                            camera_status,
                            sequence,
                            last_timestamp,
                            last_inference_ms,
                            last_processing_fps,
                            crowd_status,
                            {
                                **last_performance,
                                **latest_resources,
                                "processed_frames": processed_frames,
                                "display_ms": last_display_ms,
                                "display_fps": (
                                    display_stats.count + 1
                                ) / max(time.monotonic() - started, 1e-9),
                                "inference_throughput_fps": (
                                    processed_frames + 1
                                ) / max(time.monotonic() - started, 1e-9),
                                "end_to_end_latency_ms": last_end_to_end_latency_ms,
                            },
                            marker_radius=getattr(args, "marker_radius", 2),
                            marker_points=current_points,
                            display_count=(
                                last_count if last_count is not None else "--"
                            ),
                            next_update_in=count_update_timer.seconds_until_due(),
                        )
                        initialize_recording(frame)
                        if writer is not None:
                            writer.write(frame)

                        processing_seconds = max(
                            time.perf_counter() - processing_started,
                            1e-9,
                        )
                        processing_ms = processing_seconds * 1000.0
                        count_stats.add(
                            last_count if last_count is not None else 0
                        )
                        processing_stats.add(processing_ms)
                        processed_frames += 1
                        latest_resources = resource_monitor.sample()
                        cpu_stats.add(latest_resources["cpu_percent"])
                        last_processing_fps = last_performance["processing_fps"]
                        if inference_succeeded:
                            inference_stats.add(last_inference_ms)
                            preprocessing_stats.add(last_preprocessing_ms)
                            postprocessing_stats.add(last_postprocessing_ms)
                            end_to_end_latency_stats.add(
                                last_end_to_end_latency_ms
                            )
                            rolling_performance.add(
                                last_preprocessing_ms,
                                last_inference_ms,
                                last_postprocessing_ms,
                                processing_ms,
                            )
                            last_performance = rolling_performance.snapshot()

                        csv_writer.writerow({
                            "frame_number": frame_number,
                            "stream_timestamp": last_timestamp,
                            "estimated_crowd_count": (
                                last_count if last_count is not None else ""
                            ),
                            "predicted_head_point_count": (
                                last_count if last_count is not None else ""
                            ),
                            "preprocessing_time_ms": (
                                f"{last_preprocessing_ms:.3f}"
                            ),
                            "inference_time_ms": f"{last_inference_ms:.3f}",
                            "postprocessing_time_ms": (
                                f"{last_postprocessing_ms:.3f}"
                            ),
                            "total_processing_time_ms": f"{processing_ms:.3f}",
                            "inference_fps": (
                                f"{last_performance['inference_fps']:.3f}"
                            ),
                            "inference_throughput_fps": (
                                f"{processed_frames / max(time.monotonic() - started, 1e-9):.3f}"
                            ),
                            "processing_fps": f"{last_processing_fps:.3f}",
                            "display_fps": (
                                f"{display_stats.count / max(time.monotonic() - started, 1e-9):.3f}"
                            ),
                            "end_to_end_latency_ms": (
                                f"{last_end_to_end_latency_ms:.3f}"
                            ),
                            "cpu_percent": f"{latest_resources['cpu_percent']:.1f}",
                            "memory_mb": f"{latest_resources['memory_mb']:.1f}",
                            "camera_connection_status": camera_status,
                            "zone_occupancy_json": (
                                json.dumps(zone_counts, separators=(",", ":"))
                                if zone_counts is not None
                                else ""
                            ),
                            "total_occupancy": (
                                sum(zone_counts.values()) if zone_counts is not None else ""
                            ),
                            "published_zone_occupancy_json": (
                                json.dumps(
                                    last_zone_publication["zone_counts"],
                                    separators=(",", ":"),
                                )
                                if last_zone_publication is not None
                                else ""
                            ),
                            "published_total_occupancy": (
                                last_zone_publication["total"]
                                if last_zone_publication is not None
                                else ""
                            ),
                            "occupancy_window_published": zone_published_this_frame,
                        })
                        print(
                            f"Frame {frame_number}: "
                            f"{last_count if last_count is not None else 'N/A'} people, "
                            f"inference {last_performance['inference_ms']:.1f} ms "
                            f"({last_performance['inference_fps']:.2f} FPS), "
                            f"processing {last_processing_fps:.2f} FPS, "
                            f"CPU {latest_resources['cpu_percent']:.0f}%, "
                            f"RAM {latest_resources['memory_mb']:.0f} MiB"
                        )

                    if not args.no_display and last_frame is not None:
                        display_started = time.perf_counter()
                        if not display_window_created:
                            if args.display_width is None:
                                display_size = automatic_display_size(
                                    last_frame.shape[1],
                                    last_frame.shape[0],
                                )
                            else:
                                display_size = (
                                    args.display_width,
                                    args.display_height,
                                )
                            window_flags = cv2.WINDOW_NORMAL | getattr(
                                cv2,
                                "WINDOW_FREERATIO",
                                0,
                            )
                            cv2.namedWindow(LIVE_WINDOW_NAME, window_flags)
                            cv2.resizeWindow(
                                LIVE_WINDOW_NAME,
                                display_size[0],
                                display_size[1],
                            )
                            display_window_created = True

                        viewport_size = live_window_size(
                            LIVE_WINDOW_NAME,
                            display_size,
                        )
                        display_frame, display_transform = fit_frame_to_display(
                            last_frame,
                            viewport_size,
                        )
                        display_points = np.empty((0, 2), dtype=np.float32)
                        draw_live_overlay(
                            display_frame,
                            display_points,
                            camera_status,
                            last_frame_number,
                            last_timestamp,
                            last_inference_ms,
                            last_processing_fps,
                            (
                                status_for_count(
                                    last_count,
                                    args.low_max_count,
                                    args.moderate_max_count,
                                )
                                if last_count is not None
                                else "WAITING FOR COUNT"
                            ),
                            {
                                **last_performance,
                                **latest_resources,
                                "processed_frames": processed_frames,
                                "display_ms": last_display_ms,
                                "display_fps": (
                                    display_stats.count + 1
                                ) / max(time.monotonic() - started, 1e-9),
                                "inference_throughput_fps": (
                                    processed_frames
                                ) / max(time.monotonic() - started, 1e-9),
                                "end_to_end_latency_ms": last_end_to_end_latency_ms,
                            },
                            marker_radius=getattr(args, "marker_radius", 2),
                            marker_points=display_points,
                            display_count=(
                                last_count if last_count is not None else "--"
                            ),
                            next_update_in=count_update_timer.seconds_until_due(),
                        )
                        cv2.imshow(LIVE_WINDOW_NAME, display_frame)
                        display_key = cv2.waitKey(1) & 0xFF
                        last_display_ms = (
                            time.perf_counter() - display_started
                        ) * 1000.0
                        display_stats.add(last_display_ms)
                        if display_key == ord("q"):
                            interrupted = True
                            break

                    if reader_finished:
                        if failure_reason:
                            print(f"RTSP stopped: {failure_reason}")
                        break
            except KeyboardInterrupt:
                interrupted = True
                print("RTSP monitoring interrupted by Ctrl+C.")

        stopped = reader.stop()
        if writer is not None:
            writer.release()
            writer = None
        if zone_aggregator is not None:
            update_zone_publication(zone_aggregator.close())
        if not stopped:
            raise RuntimeError(
                "RTSP frame reader did not stop within its configured timeouts."
            )
        if not args.no_display:
            cv2.destroyAllWindows()

        monitoring_duration = time.monotonic() - started
        summary = {
            "source_type": "RTSP",
            "checkpoint": str(args.checkpoint.resolve()),
            **device_summary(next(model.parameters()).device),
            "recording_enabled": output_path is not None,
            "output_video": str(output_path) if output_path is not None else None,
            "csv_results": str(csv_path),
            "total_processed_frames": processed_frames,
            "average_crowd_count": count_stats.mean if count_stats.count else None,
            "maximum_crowd_count": count_stats.maximum,
            "minimum_crowd_count": count_stats.minimum,
            "average_inference_time_ms": inference_stats.mean,
            "average_preprocessing_time_ms": preprocessing_stats.mean,
            "average_postprocessing_time_ms": postprocessing_stats.mean,
            "average_total_processing_time_ms": processing_stats.mean,
            "average_display_time_ms": (
                display_stats.mean if display_stats.count else None
            ),
            "display_fps": (
                display_stats.count / monitoring_duration
                if display_stats.count and monitoring_duration > 0
                else 0.0
            ),
            "average_end_to_end_latency_ms": (
                end_to_end_latency_stats.mean
                if end_to_end_latency_stats.count
                else None
            ),
            "maximum_end_to_end_latency_ms": (
                end_to_end_latency_stats.maximum
                if end_to_end_latency_stats.count
                else None
            ),
            "average_display_updates_per_second": (
                display_stats.count / monitoring_duration
                if display_stats.count and monitoring_duration > 0
                else 0.0
            ),
            "average_display_fps": (
                display_stats.count / monitoring_duration
                if display_stats.count and monitoring_duration > 0
                else 0.0
            ),
            "average_processing_fps": (
                processed_frames * 1000.0 / processing_stats.total
                if processing_stats.total > 0
                else 0.0
            ),
            "average_processed_frame_fps_over_monitoring": (
                processed_frames / monitoring_duration
                if monitoring_duration > 0
                else 0.0
            ),
            "average_inference_fps": (
                processed_frames * 1000.0 / inference_stats.total
                if inference_stats.total > 0
                else 0.0
            ),
            "average_inference_throughput_fps": (
                processed_frames / monitoring_duration
                if monitoring_duration > 0
                else 0.0
            ),
            "rolling_window_frames": 30,
            "final_rolling_performance": last_performance,
            "average_cpu_percent": cpu_stats.mean,
            "memory_mb": latest_resources["memory_mb"],
            "peak_memory_mb": latest_resources["peak_memory_mb"],
            "total_stream_monitoring_duration_seconds": monitoring_duration,
            "reconnection_attempts": reader.reconnection_attempts,
            "final_camera_status": last_camera_status,
            "source_fps_reported": reader.source_fps or None,
            "source_frame_size": (
                list(reader.source_frame_size)
                if reader.source_frame_size is not None
                else None
            ),
            "stream_failure_reason": failure_reason,
            "frame_skip": args.frame_skip,
            "confidence_threshold": args.threshold,
            "crowd_status_thresholds": {
                "low": f"0-{args.low_max_count}",
                "moderate": f"{args.low_max_count + 1}-{args.moderate_max_count}",
                "high": f"above {args.moderate_max_count}",
            },
            "crowd_status_note": (
                "Illustrative demonstration thresholds only; not validated "
                "safety thresholds."
            ),
            "timing_note": (
                "Inference time measures the P2PNet forward pass only. Total "
                "processing time per selected frame includes preprocessing, "
                "inference, point filtering, overlay drawing, and optional video "
                "writing. Display update time is measured separately and is not "
                "included in processing FPS; stream monitoring duration includes "
                "connection waits."
            ),
            "source_url_redacted": True,
            "interrupted_by_user": interrupted,
            "camera_id": zone_config["camera_id"] if zone_config is not None else None,
            "zone_occupancy": (
                last_zone_publication["zone_counts"]
                if last_zone_publication is not None
                else ({zone["name"]: 0 for zone in zone_config["zones"]} if zone_config is not None else None)
            ),
            "total_occupancy": (
                last_zone_publication["total"]
                if last_zone_publication is not None
                else (0 if zone_config is not None else None)
            ),
            "occupancy_window_seconds": (
                DEFAULT_WINDOW_SECONDS if zone_config is not None else None
            ),
            "zone_occupancy_updates": (
                zone_occupancy_updates if zone_config is not None else None
            ),
        }
        with temporary_summary.open("w", encoding="utf-8") as summary_file:
            json.dump(summary, summary_file, indent=2)

        if output_path is not None and recording_started:
            temporary_video.replace(output_path)
        temporary_csv.replace(csv_path)
        temporary_summary.replace(summary_path)
        completed = True
        print(json.dumps(summary, indent=2))
        if output_path is not None and processed_frames:
            print(f"Annotated RTSP recording: {output_path}")
        print(f"RTSP frame counts CSV: {csv_path}")
        print(f"RTSP summary: {summary_path}")

        if failure_reason:
            raise RuntimeError(
                "{} Processed {} frame(s); partial CSV and summary were saved to "
                "{} and {}.".format(
                    failure_reason,
                    processed_frames,
                    csv_path,
                    summary_path,
                )
            )
    finally:
        if not reader.stop():
            print("Warning: RTSP frame reader did not stop within its timeout.")
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if not completed:
            for path in (temporary_video, temporary_csv, temporary_summary):
                if path is not None and path.exists():
                    path.unlink()


def select_zone(zone_config, camera_id, input_func=None, output_fn=print):
    input_func = input_func or input
    zones = zone_config["zones"]
    output_fn(f"\nAvailable zones for camera {camera_id}:")
    for index, zone in enumerate(zones, start=1):
        output_fn(f"{index}. {zone['name']}")
    output_fn("Q. Quit")

    while True:
        try:
            answer = input_func("Select a zone number (or Q to quit): ").strip()
        except EOFError:
            return None
        if answer.lower() == "q":
            return None
        try:
            selection = int(answer)
        except ValueError:
            output_fn("Invalid selection. Enter a listed zone number or Q.")
            continue
        if 1 <= selection <= len(zones):
            return selection - 1
        output_fn("Invalid selection. Enter a listed zone number or Q.")


def select_monitoring_mode(
    input_func=None,
    output_fn=print,
    terminal_only=True,
    live_video=True,
):
    input_func = input_func or input
    output_fn("Select Monitoring Mode:")
    options = []
    if terminal_only:
        options.append(("1", False, "Terminal Monitoring Only"))
    if live_video:
        number = "2" if terminal_only else "1"
        options.append((number, True, "Live Video + Terminal Monitoring"))
    exit_number = "3" if terminal_only and live_video else str(len(options) + 1)
    for number, _, label in options:
        output_fn(f"{number}. {label}")
    output_fn(f"{exit_number}. Exit")

    while True:
        try:
            choice = input_func("Enter your choice: ").strip()
        except EOFError:
            return None
        if choice.lower() == "q":
            return None
        for number, show_video, _ in options:
            if choice == number:
                return show_video
        if choice == exit_number:
            return None
        valid_choices = ", ".join(number for number, _, _ in options)
        output_fn(f"Invalid choice. Enter {valid_choices}, or {exit_number} to exit.")


def monitor_selected_zone(
    args,
    model,
    reader,
    zone_config,
    zone_index,
    last_sequence,
    output_fn=print,
    clock=time.monotonic,
    wall_clock=datetime.now,
):
    zone = zone_config["zones"][zone_index]
    show_video = getattr(args, "show_video", False)
    next_report = clock() + args.report_interval
    last_prediction = None
    last_prediction_at = None
    last_status = None
    interrupted = False
    display_window_created = False
    postprocessor = getattr(args, "postprocessor", None)
    last_tracker_sequence = last_sequence
    update_timer = CountUpdateTimer()
    last_count = None
    last_inference_ms = 0.0

    output_fn(f"\nCamera No    : {args.camera_id}")
    output_fn(f"Selected Camera Group: {zone['name']}")
    output_fn("\nTimestamp            Camera     Frame No    Crowd Count  Status")

    try:
        while True:
            (
                sequence,
                frame,
                _,
                camera_status,
                reader_finished,
                failure_reason,
            ) = reader.get_latest(last_sequence, timeout=0.1)
            current_status = (
                "DISCONNECTED"
                if reader_finished and camera_status == "CONNECTED"
                else camera_status
            )
            if sequence > last_sequence:
                last_sequence = sequence
            if camera_status != last_status:
                if camera_status in {"CONNECTED", "RECONNECTING", "DISCONNECTED"}:
                    output_fn(f"RTSP status: {camera_status}")
                last_status = camera_status

            prediction_updated = False
            current_points = []
            if frame is not None and sequence > last_tracker_sequence:
                sequence_gap = sequence - last_tracker_sequence
                should_infer = update_timer.is_due()
                if should_infer:
                    if postprocessor is not None and sequence_gap > 1:
                        postprocessor.advance(sequence_gap - 1)
                elif postprocessor is not None:
                    postprocessor.advance(sequence_gap)
                last_tracker_sequence = sequence
                if should_infer:
                    try:
                        (
                            points,
                            last_inference_ms,
                            _,
                            _,
                        ) = prepare_and_infer(
                            frame,
                            model,
                            args.threshold,
                            args.max_long_edge,
                            postprocessor,
                        )
                    except (
                        RuntimeError,
                        ValueError,
                        TypeError,
                        IndexError,
                        cv2.error,
                    ) as error:
                        output_fn(
                            f"Inference failed for camera '{args.camera_id}' "
                            f"({type(error).__name__}); keeping the last count."
                        )
                    else:
                        current_points = points
                        last_count = len(points)
                        last_prediction = (sequence, last_count)
                        prediction_updated = True
                if show_video:
                    crowd_status = (
                        status_for_count(
                            last_count,
                            getattr(args, "low_max_count", 20),
                            getattr(args, "moderate_max_count", 50),
                        )
                        if last_count is not None
                        else "WAITING FOR COUNT"
                    )
                    timestamp = wall_clock().strftime("%Y-%m-%d %H:%M:%S")
                    draw_live_overlay(
                        frame,
                        current_points,
                        current_status,
                        sequence,
                        timestamp,
                        last_inference_ms,
                        0.0,
                        crowd_status,
                        marker_radius=getattr(args, "marker_radius", 2),
                        marker_points=current_points,
                        display_count=(
                            last_count if last_count is not None else "--"
                        ),
                        next_update_in=update_timer.seconds_until_due(),
                    )
                    if not display_window_created:
                        cv2.namedWindow(LIVE_WINDOW_NAME, cv2.WINDOW_NORMAL)
                        display_window_created = True
                    cv2.imshow(LIVE_WINDOW_NAME, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return last_sequence, True

            current_time = clock()
            if prediction_updated:
                last_prediction_at = current_time
            if current_time >= next_report:
                if last_prediction is None:
                    frame_number, crowd_count = "N/A", "N/A"
                    status = current_status
                else:
                    frame_number, crowd_count = last_prediction
                    result_age = max(0.0, current_time - last_prediction_at)
                    if current_status != "CONNECTED":
                        status = current_status
                    elif result_age < args.report_interval:
                        status = "LIVE"
                    else:
                        status = f"STALE ({result_age:.1f}s)"
                timestamp = wall_clock().strftime("%Y-%m-%d %H:%M:%S")
                output_fn(
                    f"{timestamp}  {args.camera_id:<10} "
                    f"{frame_number!s:<11} {crowd_count!s:<12} {status}"
                )
                next_report += args.report_interval
                while next_report <= current_time:
                    next_report += args.report_interval

            if reader_finished:
                if failure_reason:
                    output_fn(f"RTSP stopped: {failure_reason}")
                return last_sequence, True
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if interrupted:
            output_fn(f"\nStopped monitoring camera group '{zone['name']}'.")
        if display_window_created:
            cv2.destroyWindow(LIVE_WINDOW_NAME)
    return last_sequence, False


def select_logical_zone(zone_cameras, input_func=None, output_fn=print):
    input_func = input_func or input
    zone_names = list(zone_cameras)
    output_fn("\nAvailable logical zones:")
    for index, zone_name in enumerate(zone_names, start=1):
        camera_names = ", ".join(
            f"{camera['name']} ({camera['camera_id']})"
            for camera in zone_cameras[zone_name]
        )
        output_fn(f"{index}. {zone_name} - Cameras: {camera_names}")
    output_fn("Q. Quit")

    while True:
        try:
            answer = input_func("Select a zone number (or Q to quit): ").strip()
        except EOFError:
            return None
        if answer.lower() == "q":
            return None
        try:
            selection = int(answer)
        except ValueError:
            output_fn("Invalid selection. Enter a listed zone number or Q.")
            continue
        if 1 <= selection <= len(zone_names):
            return zone_names[selection - 1]
        output_fn("Invalid selection. Enter a listed zone number or Q.")


def select_monitoring_zone(
    monitoring_zones,
    cameras,
    input_func=None,
    output_fn=print,
):
    input_func = input_func or input
    cameras_by_id = {camera["camera_id"]: camera for camera in cameras}
    output_fn("\nAvailable monitoring zones:")
    for index, zone in enumerate(monitoring_zones, start=1):
        members = []
        for camera_id in zone["camera_ids"]:
            camera = cameras_by_id.get(camera_id)
            if camera is None:
                members.append(f"{camera_id} (disabled)")
            else:
                members.append(f"{camera['name']} ({camera_id})")
        output_fn(
            f"{index}. {zone['id']} - {zone['name']} | Cameras: "
            + ", ".join(members)
        )
    output_fn("Q. Quit")

    while True:
        try:
            answer = input_func("Select a monitoring zone number (or Q to quit): ").strip()
        except EOFError:
            return None
        if answer.lower() == "q":
            return None
        try:
            selection = int(answer)
        except ValueError:
            output_fn("Invalid selection. Enter a listed zone number or Q.")
            continue
        if 1 <= selection <= len(monitoring_zones):
            return monitoring_zones[selection - 1]
        output_fn("Invalid selection. Enter a listed zone number or Q.")


def _emit_monitor_table_rows(output_fn, rows, previous_row_count):
    if output_fn is print and sys.stdout.isatty() and previous_row_count:
        print(f"\033[{previous_row_count}A", end="")
        for row in rows:
            print(f"\033[2K{row}")
        return
    for row in rows:
        output_fn(row)


def camera_grid_shape(camera_count):
    if type(camera_count) is not int or camera_count < 1:
        raise ValueError("A camera dashboard requires at least one camera.")
    if camera_count == 1:
        return 1, 1
    if camera_count == 2:
        return 1, 2
    if camera_count <= 4:
        return 2, 2
    columns = math.ceil(math.sqrt(camera_count))
    return math.ceil(camera_count / columns), columns


def _draw_dashboard_text(image, text, origin, max_width, scale, color, thickness=1):
    while text and cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        thickness,
    )[0][0] > max_width:
        text = text[:-1]
    if text:
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


def _draw_camera_polygons(frame, config):
    if config is None:
        return
    height, width = frame.shape[:2]
    colors = (
        (40, 220, 40),
        (255, 170, 30),
        (220, 80, 240),
        (30, 210, 230),
        (255, 90, 90),
    )
    for index, zone in enumerate(config["zones"]):
        polygon = np.asarray(
            [
                (round(x * width), round(y * height))
                for x, y in zone["polygon"]
            ],
            dtype=np.int32,
        )
        cv2.polylines(
            frame,
            [polygon],
            True,
            colors[index % len(colors)],
            2,
            cv2.LINE_AA,
        )
    for exclusion in config.get("exclusion_regions", []):
        polygon = np.asarray(
            [
                (round(x * width), round(y * height))
                for x, y in exclusion["polygon"]
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [polygon], True, (0, 0, 255), 2, cv2.LINE_AA)
    if config.get("floor_boundary") is not None:
        polygon = np.asarray(
            [
                (round(x * width), round(y * height))
                for x, y in config["floor_boundary"]
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [polygon], True, (255, 255, 0), 2, cv2.LINE_AA)


def zone_camera_count_summary(monitors):
    camera_ids = set()
    counts = []
    unavailable = 0
    for monitor in monitors:
        camera_id = monitor["camera"]["camera_id"]
        if camera_id in camera_ids:
            raise ValueError(
                f"Camera '{camera_id}' appears more than once in this monitoring zone."
            )
        camera_ids.add(camera_id)
        prediction = monitor.get("last_prediction")
        if prediction is None:
            unavailable += 1
        else:
            counts.append(prediction[1])
    return (sum(counts) if counts else None), unavailable


def render_camera_dashboard(
    zone_id,
    zone_name,
    monitors,
    total_count,
    unavailable_count,
    display_bounds=None,
):
    rows, columns = camera_grid_shape(len(monitors))
    max_width, max_height = display_bounds or available_display_bounds()
    max_width = max(1, int(max_width))
    max_height = max(1, int(max_height))
    header_height = min(66, max(48, int(max_height * 0.09)))
    tile_width = max(1, max_width // columns)
    tile_height = max(1, (max_height - header_height) // rows)
    canvas_height = header_height + tile_height * rows
    canvas_width = tile_width * columns
    if canvas_height < max_height:
        canvas_height = max_height
    if canvas_width < max_width:
        canvas_width = max_width
    title_height = min(44, max(25, tile_height // 6))
    footer_height = min(32, max(22, tile_height // 7))
    video_height = max(1, tile_height - title_height - footer_height)
    canvas = np.zeros(
        (canvas_height, canvas_width, 3),
        dtype=np.uint8,
    )
    canvas[:] = (24, 24, 24)
    total_text = (
        "N/A"
        if total_count is None
        else f"{total_count} people"
        + (
            f" (partial; {unavailable_count} unavailable)"
            if unavailable_count
            else ""
        )
    )
    cv2.putText(
        canvas,
        "LIVE CAMERA MONITOR",
        (12, min(25, header_height - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"TOTAL CROWD COUNT: {total_text}",
        (12, min(51, header_height - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )

    for index, monitor in enumerate(monitors):
        row, column = divmod(index, columns)
        x0 = column * tile_width
        y0 = header_height + row * tile_height
        tile = np.full(
            (tile_height, tile_width, 3),
            (38, 38, 38),
            dtype=np.uint8,
        )
        cv2.rectangle(
            tile,
            (0, 0),
            (tile_width - 1, tile_height - 1),
            (95, 95, 95),
            1,
        )
        camera = monitor["camera"]
        scale = max(0.25, min(0.48, tile_width / 1400.0))
        title = f"{camera['name']} | {camera['camera_id']}"
        _draw_dashboard_text(
            tile,
            title,
            (8, min(18, tile_height - 2)),
            tile_width - 16,
            scale,
            (255, 255, 255),
        )
        status = monitor.get("display_status", "CONNECTING")
        status_color = (
            (80, 225, 100)
            if status == "CONNECTED"
            else (0, 190, 255)
            if status in {"CONNECTING", "RECONNECTING"}
            else (70, 70, 255)
        )
        _draw_dashboard_text(
            tile,
            f"STATUS: {status}",
            (8, min(38, tile_height - 2)),
            tile_width - 16,
            scale,
            status_color,
        )
        frame = monitor.get("latest_frame")
        if frame is None:
            message = monitor.get("failure_reason") or monitor.get(
                "display_error",
                "Waiting for a camera frame.",
            )
            cv2.putText(
                tile,
                "VIDEO UNAVAILABLE",
                (8, title_height + min(26, video_height)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (90, 90, 255),
                1,
                cv2.LINE_AA,
            )
            _draw_dashboard_text(
                tile,
                message,
                (8, min(tile_height - footer_height - 4, title_height + 48)),
                tile_width - 16,
                max(0.22, scale * 0.8),
                (220, 220, 220),
            )
        else:
            display_frame = frame.copy()
            video, _ = fit_frame_to_display(
                display_frame,
                (tile_width, video_height),
            )
            tile[title_height:title_height + video_height] = video

        count = monitor.get("count")
        count_text = "N/A" if count is None else str(count)
        inference_ms = monitor.get("inference_ms")
        performance = (
            "inference pending"
            if inference_ms is None
            else f"{inference_ms:.1f} ms / {1000.0 / max(inference_ms, 0.01):.1f} FPS"
        )
        update_timer = monitor.get("count_update_timer")
        if update_timer is not None:
            performance += (
                f" | NEXT UPDATE: {update_timer.seconds_until_due():.1f}s"
            )
        _draw_dashboard_text(
            tile,
            f"FRAME: {monitor.get('sequence', 'N/A')} | COUNT: {count_text} | {performance}",
            (8, tile_height - 6),
            tile_width - 16,
            max(0.22, scale * 0.85),
            (0, 220, 255),
        )
        canvas[y0:y0 + tile_height, x0:x0 + tile_width] = tile
    return canvas


def monitor_cameras_for_zone(
    args,
    model,
    cameras,
    zone_name,
    zone_number=None,
    output_fn=print,
    clock=time.monotonic,
    wall_clock=datetime.now,
):
    is_monitoring_group = isinstance(zone_name, dict)
    if is_monitoring_group:
        monitoring_zone = zone_name
        zone_id = monitoring_zone["id"]
        display_zone_name = monitoring_zone["name"]
    else:
        display_zone_name = zone_name
        zone_id = f"Zone {zone_number}" if zone_number is not None else zone_name

    monitors = []
    camera_ids = set()
    base_postprocessor = getattr(args, "postprocessor", None)
    for camera in cameras:
        camera_id = camera["camera_id"]
        if camera_id in camera_ids:
            raise ValueError(
                    f"Camera '{camera_id}' appears more than once in this monitoring zone."
            )
        camera_ids.add(camera_id)
        zone_config = camera.get("zone_config")
        monitors.append({
            "camera": camera,
            "zone_config": zone_config,
            "zone": None,
            "sequence": camera.get("sequence", 0),
            "assigner": None,
            "checked_frame_size": None,
            "last_prediction": None,
            "last_prediction_at": None,
            "last_points": None,
            "tracked_points": np.empty((0, 2), dtype=np.float32),
            "postprocessor": (
                base_postprocessor.clone()
                if base_postprocessor is not None
                else None
            ),
            "tracker_sequence": camera.get("sequence", 0),
            "inference_ms": None,
            "inference_error": None,
            "count_update_timer": CountUpdateTimer(),
            "latest_frame": None,
            "camera_status": "CONNECTING",
            "display_status": "CONNECTING",
            "display_error": None,
            "failure_reason": camera.get("reader_start_error"),
            "finished": False,
            "count": None,
            "marker_radius": getattr(args, "marker_radius", 2),
        })

    output_fn("\nMonitoring Cameras:")
    for monitor in monitors:
        camera = monitor["camera"]
        output_fn(f"- {camera['name']} ({camera['camera_id']})")
    next_report = clock() + args.report_interval
    interrupted = False
    display_window_created = False
    report_row_count = 0

    try:
        while True:
            for monitor in monitors:
                camera = monitor["camera"]
                monitor["tracked_points"] = np.empty(
                    (0, 2),
                    dtype=np.float32,
                )
                reader = camera.get("reader")
                if reader is None:
                    monitor["camera_status"] = "UNAVAILABLE"
                    monitor["display_status"] = "UNAVAILABLE"
                    continue
                (
                    sequence,
                    frame,
                    _,
                    camera_status,
                    reader_finished,
                    failure_reason,
                ) = reader.get_latest(monitor["sequence"], timeout=0)
                if sequence > monitor["sequence"]:
                    monitor["sequence"] = sequence
                    camera["sequence"] = sequence
                    if frame is not None:
                        monitor["latest_frame"] = frame
                if failure_reason:
                    monitor["failure_reason"] = failure_reason
                if reader_finished and camera_status == "CONNECTED":
                    camera_status = "DISCONNECTED"
                monitor["camera_status"] = camera_status
                monitor["finished"] = reader_finished

                monitor["display_status"] = (
                    "INFERENCE ERROR"
                    if monitor["inference_error"]
                    else camera_status
                )

                if (
                    frame is None
                    or sequence <= 0
                    or sequence <= monitor.get("last_inference_sequence", 0)
                ):
                    continue
                monitor["last_inference_sequence"] = sequence
                sequence_gap = max(
                    1,
                    sequence - monitor["tracker_sequence"],
                )
                if not monitor["count_update_timer"].is_due():
                    if monitor["postprocessor"] is not None:
                        monitor["postprocessor"].advance(sequence_gap)
                    monitor["tracker_sequence"] = sequence
                    continue
                if (
                    monitor["postprocessor"] is not None
                    and sequence_gap > 1
                ):
                    monitor["postprocessor"].advance(sequence_gap - 1)
                monitor["tracker_sequence"] = sequence
                try:
                    points, inference_ms, _, _ = prepare_and_infer(
                        frame,
                        model,
                        args.threshold,
                        args.max_long_edge,
                        monitor["postprocessor"],
                    )
                except (RuntimeError, ValueError, TypeError, IndexError, cv2.error) as error:
                    monitor["inference_error"] = (
                        f"{type(error).__name__}: {error}"
                    )
                    monitor["display_status"] = "INFERENCE ERROR"
                    output_fn(
                        f"Inference failed for camera '{camera['camera_id']}' "
                        f"({type(error).__name__}); other cameras remain active."
                    )
                else:
                    monitor["tracked_points"] = getattr(
                        monitor["postprocessor"],
                        "tracked_points",
                        points,
                    )
                    count = len(points)
                    monitor["last_prediction"] = (sequence, count)
                    monitor["last_points"] = points.copy()
                    monitor["count"] = count
                    monitor["inference_ms"] = inference_ms
                    monitor["last_prediction_at"] = clock()
                    monitor["inference_error"] = None
                    monitor["display_status"] = camera_status

            current_time = clock()
            total_count, unavailable_count = zone_camera_count_summary(monitors)
            if args.show_video:
                dashboard = render_camera_dashboard(
                    zone_id,
                    display_zone_name,
                    monitors,
                    total_count,
                    unavailable_count,
                )
                if not display_window_created:
                    cv2.namedWindow(LIVE_WINDOW_NAME, cv2.WINDOW_NORMAL)
                    display_window_created = True
                cv2.imshow(LIVE_WINDOW_NAME, dashboard)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return True

            if current_time >= next_report:
                lines = [
                    "=" * 50,
                    "LIVE MONITORING",
                    f"CAMERA GROUP: {display_zone_name}",
                    "=" * 50,
                    "",
                ]
                for monitor in monitors:
                    camera = monitor["camera"]
                    count = (
                        "N/A"
                        if monitor["count"] is None
                        else str(monitor["count"])
                    )
                    status = {
                        "CONNECTED": "Connected",
                        "DISCONNECTED": "Disconnected",
                        "RECONNECTING": "Reconnecting",
                        "CONNECTING": "Connecting",
                        "UNAVAILABLE": "Unavailable",
                        "STOPPED": "Stopped",
                    }.get(monitor["display_status"], monitor["display_status"])
                    if monitor["inference_error"]:
                        status = "Inference error"
                    lines.append(
                        f"{camera['camera_id']} | {camera['name']} | "
                        f"Frame: {monitor['sequence']} | "
                        f"Count: {count} | {status}"
                    )
                lines.extend(["", "-" * 50])
                if total_count is None:
                    total_line = (
                        "TOTAL CROWD COUNT: N/A (no camera counts available)"
                    )
                elif unavailable_count:
                    total_line = (
                        f"TOTAL CROWD COUNT: {total_count} PEOPLE "
                        f"(PARTIAL: {unavailable_count} camera count(s) unavailable)"
                    )
                else:
                    total_line = f"TOTAL CROWD COUNT: {total_count} PEOPLE"
                lines.extend([total_line, "-" * 50])
                _emit_monitor_table_rows(output_fn, lines, report_row_count)
                report_row_count = len(lines)
                next_report += args.report_interval
                while next_report <= current_time:
                    next_report += args.report_interval

            if (
                not is_monitoring_group
                and monitors
                and all(monitor["finished"] for monitor in monitors)
            ):
                return True
            time.sleep(0.01)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if interrupted:
            output_fn(f"\nStopped monitoring zone '{display_zone_name}'.")
        if display_window_created:
            cv2.destroyWindow(LIVE_WINDOW_NAME)
    return False


def run_interactive_cameras(
    args,
    model,
    cameras,
    input_func=None,
    output_fn=print,
    monitoring_zones=None,
):
    if not ffmpeg_backend_available():
        raise RuntimeError(
            "RTSP mode requires OpenCV built with the FFmpeg video backend."
        )
    if not hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC") or not hasattr(
        cv2, "CAP_PROP_READ_TIMEOUT_MSEC"
    ):
        raise RuntimeError(
            "This OpenCV version lacks bounded FFmpeg open/read timeouts. "
            "Upgrade OpenCV to use RTSP mode safely."
        )
    if not cameras:
        raise ValueError("At least one enabled camera is required.")
    fixed_show_video = getattr(args, "fixed_show_video", None)
    if fixed_show_video is None:
        args.show_video = select_monitoring_mode(
            input_func=input_func,
            output_fn=output_fn,
            terminal_only=args.terminal_only,
            live_video=args.live_video,
        )
    else:
        args.show_video = fixed_show_video
    if args.show_video is None:
        output_fn("Application terminated.")
        return
    if args.show_video:
        validate_display_environment()

    cameras_by_id = {camera["camera_id"]: camera for camera in cameras}
    if monitoring_zones is None:
        zones_by_name = {}
        for camera in cameras:
            zone_config = camera.get("zone_config")
            if zone_config is None or not zone_config["zones"]:
                output_fn(
                    f"No zones configured for camera '{camera['camera_id']}'. "
                    "Annotate zones before monitoring."
                )
                continue
            for zone in zone_config["zones"]:
                zones_by_name.setdefault(zone["name"], []).append(camera)
        if not zones_by_name:
            raise ValueError(
                "Interactive zone monitoring requires saved zones for at "
                "least one enabled camera."
            )
    elif not monitoring_zones:
        raise ValueError("At least one monitoring zone must be configured.")
    selected_zone = getattr(args, "selected_zone", None)
    if selected_zone is not None and monitoring_zones is not None:
        selected_zone = next(
            (
                zone
                for zone in monitoring_zones
                if selected_zone in (zone["id"], zone["name"])
            ),
            None,
        )
        if selected_zone is None:
            raise ValueError("The configured monitoring zone is not available.")

    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
    )
    started_readers = []

    def start_camera(camera):
        if camera.get("reader") is not None or camera.get("reader_start_error"):
            return
        camera["sequence"] = 0
        try:
            reader = LatestFrameReader(
                camera["rtsp_url"],
                args.reconnect_interval,
                args.max_reconnect_attempts,
                args.open_timeout_ms,
                args.read_timeout_ms,
            )
            camera["reader"] = reader
            reader.start()
        except (OSError, RuntimeError) as error:
            camera.pop("reader", None)
            camera["reader_start_error"] = type(error).__name__
            output_fn(
                f"Could not start camera '{camera['name']}' "
                f"({camera['camera_id']}): {type(error).__name__}."
            )
            return
        started_readers.append(reader)
        output_fn(
            f"Connecting to camera '{camera['name']}' "
            f"({camera['camera_id']})..."
        )

    try:
        if monitoring_zones is not None:
            while True:
                zone = selected_zone or select_monitoring_zone(
                    monitoring_zones,
                    cameras,
                    input_func=input_func,
                    output_fn=output_fn,
                )
                if zone is None:
                    break
                selected_cameras = [
                    cameras_by_id[camera_id]
                    for camera_id in zone["camera_ids"]
                    if camera_id in cameras_by_id
                ]
                if not selected_cameras:
                    output_fn(
                        f"Monitoring zone '{zone['id']}' has no enabled cameras."
                    )
                    continue
                for camera in selected_cameras:
                    start_camera(camera)
                should_exit = monitor_cameras_for_zone(
                    args,
                    model,
                    selected_cameras,
                    zone,
                    zone_number=list(monitoring_zones).index(zone) + 1,
                    output_fn=output_fn,
                )
                if should_exit:
                    break
                if selected_zone is not None:
                    break
        else:
            while True:
                zone_name = select_logical_zone(
                    zones_by_name,
                    input_func=input_func,
                    output_fn=output_fn,
                )
                if zone_name is None:
                    break
                selected_cameras = zones_by_name[zone_name]
                for camera in selected_cameras:
                    start_camera(camera)
                should_exit = monitor_cameras_for_zone(
                    args,
                    model,
                    selected_cameras,
                    zone_name,
                    zone_number=list(zones_by_name).index(zone_name) + 1,
                    output_fn=output_fn,
                )
                if should_exit:
                    break
    except KeyboardInterrupt:
        output_fn("\nApplication interrupted.")
    finally:
        stop_errors = []
        for camera in cameras:
            reader = camera.get("reader")
            if reader in started_readers and not reader.stop():
                stop_errors.append(camera["camera_id"])
        if args.show_video:
            cv2.destroyAllWindows()
        if stop_errors:
            raise RuntimeError(
                "RTSP frame readers did not stop within their configured "
                "timeouts: " + ", ".join(stop_errors)
            )
        output_fn("Application terminated.")


def run_interactive_rtsp(
    args,
    model,
    source,
    capture_factory=None,
    input_func=None,
    output_fn=print,
):
    if not ffmpeg_backend_available():
        raise RuntimeError(
            "RTSP mode requires OpenCV built with the FFmpeg video backend."
        )
    if not hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC") or not hasattr(
        cv2, "CAP_PROP_READ_TIMEOUT_MSEC"
    ):
        raise RuntimeError(
            "This OpenCV version lacks bounded FFmpeg open/read timeouts. "
            "Upgrade OpenCV to use RTSP mode safely."
        )
    zone_config = getattr(args, "zone_config", None)
    if zone_config is None or not zone_config["zones"]:
        raise ValueError(
            "Interactive zone monitoring requires at least one configured zone."
        )

    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
    )
    reader = LatestFrameReader(
        source,
        args.reconnect_interval,
        args.max_reconnect_attempts,
        args.open_timeout_ms,
        args.read_timeout_ms,
        capture_factory=capture_factory,
    )
    last_sequence = 0
    reader.start()
    try:
        output_fn("Connecting to RTSP camera...")
        last_connection_status = None
        while True:
            (
                _,
                frame,
                _,
                camera_status,
                reader_finished,
                failure_reason,
            ) = reader.get_latest(0, timeout=0.1)
            if frame is not None:
                output_fn(
                    f"Connected to camera {args.camera_id}: "
                    f"{frame.shape[1]}x{frame.shape[0]}."
                )
                break
            if reader_finished:
                if failure_reason:
                    output_fn(f"RTSP stopped: {failure_reason}")
                return
            if (
                camera_status == "RECONNECTING"
                and camera_status != last_connection_status
            ):
                output_fn("RTSP connection lost; retrying...")
            last_connection_status = camera_status

        while True:
            selected_index = select_zone(
                zone_config,
                args.camera_id,
                input_func=input_func,
                output_fn=output_fn,
            )
            if selected_index is None:
                break
            last_sequence, reader_finished = monitor_selected_zone(
                args,
                model,
                reader,
                zone_config,
                selected_index,
                last_sequence,
                output_fn=output_fn,
            )
            if reader_finished:
                break
    except KeyboardInterrupt:
        output_fn("\nApplication interrupted.")
    finally:
        try:
            stopped = reader.stop()
        finally:
            if getattr(args, "show_video", False):
                cv2.destroyAllWindows()
        if not stopped:
            raise RuntimeError(
                "RTSP frame reader did not stop within its configured timeouts."
            )
        output_fn("Application terminated.")


def main(argv=None):
    args = parse_args() if argv is None else parse_args(argv)
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")
    if args.confidence_threshold is not None and not (
        0.0 <= args.confidence_threshold <= 1.0
        and math.isfinite(args.confidence_threshold)
    ):
        raise ValueError("--confidence-threshold must be finite and between 0 and 1.")
    if args.duplicate_distance < 0:
        raise ValueError("--duplicate-distance cannot be negative.")
    if args.edge_margin < 0:
        raise ValueError("--edge-margin cannot be negative.")
    if args.track_max_distance < 0:
        raise ValueError("--track-max-distance cannot be negative.")
    if args.track_max_missed < 0:
        raise ValueError("--track-max-missed cannot be negative.")
    if args.temporal_confirmation < 1 or args.temporal_confirmation > args.temporal_window:
        raise ValueError("--temporal-confirmation must be within 1..temporal-window.")
    if not 0 < args.coordinate_alpha <= 1:
        raise ValueError("--coordinate-alpha must be in (0, 1].")
    if not 0 < args.count_ema_alpha <= 1:
        raise ValueError("--count-ema-alpha must be in (0, 1].")
    if args.interop_threads < 1:
        raise ValueError("--interop-threads must be at least 1.")
    if args.opencv_threads < 0:
        raise ValueError("--opencv-threads cannot be negative.")
    if not 1 <= args.marker_radius <= 10:
        raise ValueError("--marker-radius must be between 1 and 10.")
    if args.max_long_edge < 128:
        raise ValueError("--max-long-edge must be at least 128.")
    if args.threads < 0:
        raise ValueError("--threads cannot be negative.")
    if args.low_max_count < 0 or args.moderate_max_count <= args.low_max_count:
        raise ValueError(
            "Crowd status thresholds must satisfy "
            "0 <= --low-max-count < --moderate-max-count."
        )
    if args.max_frames < 0:
        raise ValueError("--max-frames cannot be negative.")
    if not math.isfinite(args.threshold):
        raise ValueError("--threshold must be finite.")
    if args.frame_skip < 1:
        raise ValueError("--frame-skip must be at least 1.")
    if not math.isfinite(args.duration) or args.duration < 0:
        raise ValueError("--duration must be a finite, non-negative number of seconds.")
    if not math.isfinite(args.report_interval) or args.report_interval <= 0:
        raise ValueError("--report-interval must be a positive finite number of seconds.")
    if not math.isfinite(args.reconnect_interval) or args.reconnect_interval < 0:
        raise ValueError("--reconnect-interval must be finite and non-negative.")
    if args.max_reconnect_attempts < 1:
        raise ValueError("--max-reconnect-attempts must be at least 1.")
    if args.open_timeout_ms < 1 or args.read_timeout_ms < 1:
        raise ValueError("RTSP open/read timeouts must be positive milliseconds.")
    if not math.isfinite(args.recording_fps) or args.recording_fps <= 0:
        raise ValueError("--recording-fps must be a positive finite number.")
    if (args.display_width is None) != (args.display_height is None):
        raise ValueError(
            "--display-width and --display-height must be provided together."
        )
    if args.display_width is not None and (
        args.display_width < 1 or args.display_height < 1
    ):
        raise ValueError("Display dimensions must be positive.")
    if args.mode != "rtsp" and args.display_width is not None:
        raise ValueError("Display dimensions are only supported in RTSP mode.")
    if args.interactive_zones and args.mode != "rtsp":
        raise ValueError("--interactive-zones is only supported in RTSP mode.")

    args.show_video = False
    if args.interactive_zones:
        args.show_video = select_monitoring_mode()
        if args.show_video is None:
            print("Application terminated.")
            return
        if args.show_video:
            validate_display_environment()

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"P2PNet checkpoint does not exist: {checkpoint_path}")

    device = resolve_device(args.device)

    if args.mode == "rtsp":
        if args.interactive_zones and (args.record or args.output is not None):
            raise ValueError(
                "--interactive-zones cannot be combined with --record or --output."
            )
        if args.duration == 0 and args.max_frames == 0 and args.no_display:
            if not args.interactive_zones:
                print(
                    "RTSP monitoring has no duration or frame limit and no display; "
                    "press Ctrl+C to stop."
                )
        if args.record and args.output is None:
            args.output = (
                MODEL_ROOT / "outputs" / "rtsp" / "rtsp_crowd_count_output.mp4"
            )
        if args.output is not None and not args.record:
            raise ValueError("--output in RTSP mode requires --record.")
        source = resolve_rtsp_source(args)
        load_zone_config_for_source(args, source)
        if not ffmpeg_backend_available():
            raise RuntimeError(
                "RTSP mode requires OpenCV built with the FFmpeg video backend."
            )
        if not args.no_display and not args.interactive_zones:
            validate_display_environment()
        args.postprocessor = build_postprocessor(args)
        if args.threads:
            torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.interop_threads)
        if args.opencv_threads:
            cv2.setNumThreads(args.opencv_threads)
        print_runtime_summary(checkpoint_path, device, args)
        model = load_model(
            checkpoint_path,
            device,
            print,
            args.backend,
            args.onnx_model,
            args.threads,
        )
        if args.channels_last:
            if device.type != "cpu":
                raise ValueError("--channels-last is only supported for CPU inference.")
            model.to(memory_format=torch.channels_last)
        print_device_summary(device)
        if args.interactive_zones:
            try:
                run_interactive_rtsp(args, model, source)
            finally:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            return
        run_rtsp(args, model, source)
        return

    if args.source:
        raise ValueError("--source is only used with --mode rtsp.")
    if args.record:
        raise ValueError("--record is only used with --mode rtsp.")
    if args.duration > 0:
        raise ValueError("--duration is only used with --mode rtsp.")
    if args.output is None:
        args.output = Path("outputs/park_video/park_crowd_count_output.mp4")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("--output must use the .mp4 extension.")
    if not args.no_display:
        validate_display_environment()

    input_path = args.input.resolve()
    load_zone_config_for_source(args, input_path)
    output_path = args.output.resolve()
    csv_path = (
        args.csv_output.resolve()
        if args.csv_output is not None
        else output_path.parent / "park_frame_counts.csv"
    )
    summary_path = output_path.parent / "park_video_summary.json"
    save_video = not args.no_save_video
    save_csv = not args.no_save_csv
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    final_paths = [summary_path]
    if save_video:
        final_paths.append(output_path)
    if save_csv:
        final_paths.append(csv_path)
    if input_path in final_paths:
        raise ValueError("Output paths must differ from the input video path.")
    if len(set(final_paths)) != len(final_paths):
        raise ValueError("Video, CSV, and summary output paths must be different.")
    existing = [path for path in final_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing video results: "
            + ", ".join(str(path) for path in existing)
            + ". Use --overwrite to replace them."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_tag = f"{os.getpid()}.{time.time_ns()}.partial"
    temporary_video = output_path.with_name(
        f"{output_path.stem}.{temporary_tag}{output_path.suffix}"
    )
    temporary_csv = csv_path.with_name(
        f"{csv_path.stem}.{temporary_tag}{csv_path.suffix}"
    )
    temporary_summary = summary_path.with_name(
        f"{summary_path.stem}.{temporary_tag}{summary_path.suffix}"
    )

    args.postprocessor = build_postprocessor(args)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)
    if args.opencv_threads:
        cv2.setNumThreads(args.opencv_threads)
    print_runtime_summary(checkpoint_path, device, args)
    model = load_model(
        checkpoint_path,
        device,
        print,
        args.backend,
        args.onnx_model,
        args.threads,
    )
    if args.channels_last:
        if device.type != "cpu":
            raise ValueError("--channels-last is only supported for CPU inference.")
        model.to(memory_format=torch.channels_last)
    print_device_summary(device)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"OpenCV could not open input video '{input_path}'. "
            "Check that the file is a supported video format and its codec is available."
        )

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(source_fps) or source_fps <= 0:
        capture.release()
        raise RuntimeError(
            f"Input video reports an invalid frame rate ({source_fps})."
        )
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width < 1 or height < 1:
        capture.release()
        raise RuntimeError(
            f"Input video reports invalid dimensions ({width}x{height})."
        )

    writer = None
    if save_video:
        writer = cv2.VideoWriter(
            str(temporary_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            writer.release()
            raise RuntimeError(
                f"OpenCV could not create MP4 output '{output_path}'. "
                "Try a different output directory or codec-capable OpenCV build."
            )

    count_stats = RunningStats()
    inference_stats = RunningStats()
    preprocessing_stats = RunningStats()
    postprocessing_stats = RunningStats()
    processing_stats = RunningStats()
    cpu_stats = RunningStats()
    rolling_performance = RollingPerformance()
    resource_monitor = ProcessResourceMonitor()
    latest_resources = {
        "cpu_percent": 0.0,
        "memory_mb": 0.0,
        "peak_memory_mb": 0.0,
    }
    processed_frames = 0
    decoded_frames = 0
    video_started = time.perf_counter()
    count_update_timer = CountUpdateTimer()
    last_count = None
    next_report = video_started + args.report_interval
    display_window_created = False
    stopped_by_user = False

    def show_frame(frame):
        nonlocal display_window_created
        if args.no_display:
            return False
        if not display_window_created:
            cv2.namedWindow(LIVE_WINDOW_NAME, cv2.WINDOW_NORMAL)
            display_window_created = True
        cv2.imshow(LIVE_WINDOW_NAME, frame)
        return (cv2.waitKey(1) & 0xFF) == ord("q")

    zone_config = getattr(args, "zone_config", None)
    zone_assigner = ZoneAssigner(zone_config) if zone_config is not None else None
    zone_aggregator = (
        AsyncWindowMedianAggregator(
            [zone["name"] for zone in zone_config["zones"]],
            DEFAULT_WINDOW_SECONDS,
            start_time=0.0,
        )
        if zone_config is not None
        else None
    )
    last_zone_publication = None
    last_zone_update = None
    zone_occupancy_updates = []
    zone_checked_size = None

    def update_video_zone_publication(publication, timestamp):
        nonlocal last_zone_publication, last_zone_update
        if publication is not None:
            last_zone_publication = publication
            last_zone_update = timestamp
            zone_occupancy_updates.append({
                "updated_at": timestamp,
                "zone_counts": publication["zone_counts"],
                "total": publication["total"],
                "sample_count": publication["sample_count"],
            })

    completed = False
    try:
        csv_stream = (
            temporary_csv.open("w", newline="", encoding="utf-8")
            if save_csv
            else open(os.devnull, "w", newline="", encoding="utf-8")
        )
        with csv_stream as csv_file:
            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "frame_number",
                    "timestamp",
                    "estimated_crowd_count",
                    "predicted_head_point_count",
                    "preprocessing_time_ms",
                    "inference_time_ms",
                    "postprocessing_time_ms",
                    "processing_time_ms",
                    "inference_fps",
                    "inference_throughput_fps",
                    "processing_fps",
                    "cpu_percent",
                    "memory_mb",
                    "zone_occupancy_json",
                    "total_occupancy",
                    "published_zone_occupancy_json",
                    "published_total_occupancy",
                    "occupancy_window_published",
                ],
            )
            csv_writer.writeheader()
            COUNT_UPDATE_INTERVAL = 5.0

            next_count_update_timestamp = 0.0
            last_points = []
            last_tracked_points = []
            last_count = 0
            last_zone_counts = None

            with torch.inference_mode():
              while not args.max_frames or processed_frames < args.max_frames:
                    frame_started = time.perf_counter()
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if frame.shape[:2] != (height, width):
                        raise RuntimeError(
                            "Input video changed frame dimensions during decoding; "
                            "a fixed-resolution MP4 cannot preserve those frames."
                        )

                    frame_index = decoded_frames
                    frame_number = frame_index + 1
                    decoded_frames += 1
                    video_timestamp = frame_index / source_fps
                    if zone_aggregator is not None:
                        zone_publication = zone_aggregator.last_published
                        if zone_publication != last_zone_publication:
                            update_video_zone_publication(
                                zone_publication,
                                timestamp_for_frame(frame_index, source_fps),
                            )
                            zone_published_this_frame = zone_publication is not None
                    else:
                        zone_publication = None
                        zone_published_this_frame = False
                    if frame_index % args.frame_skip:
                        if (
                            writer is not None
                            and zone_config is not None
                            and not getattr(args, "hide_zone_overlay", False)
                        ):
                            draw_zone_overlay(
                                frame,
                                zone_config,
                                last_zone_publication,
                                last_zone_update,
                                seconds_until_zone_update(
                                    video_timestamp,
                                    last_zone_publication["window_start"]
                                    if last_zone_publication is not None
                                    else 0.0,
                                    DEFAULT_WINDOW_SECONDS,
                                ),
                            )
                        if writer is not None:
                            writer.write(frame)
                        continue

                    timestamp = timestamp_for_frame(frame_index, source_fps)
                    if zone_config is not None and zone_checked_size != frame.shape[:2]:
                        warn_if_camera_frame_changed(zone_config, frame)
                        zone_checked_size = frame.shape[:2]

                    # Run inference immediately, then once every 5 seconds of video time.
                    if video_timestamp >= next_count_update_timestamp:
                        (
                            points,
                            inference_ms,
                            preprocessing_ms,
                            postprocessing_ms,
                        ) = prepare_and_infer(
                            frame,
                            model,
                            args.threshold,
                            args.max_long_edge,
                            getattr(args, "postprocessor", None),
                        )

                        tracked_points = getattr(
                            args.postprocessor,
                            "tracked_points",
                            points,
                        )

                        count = len(points)

                        zone_counts = None
                        if zone_config is not None:
                            zone_counts = zone_assigner.assign(
                                points,
                                frame.shape[1],
                                frame.shape[0],
                                frame=frame,
                            )
                            zone_aggregator.submit(zone_counts, video_timestamp)

                        # Cache the latest inference results.
                        last_points = points
                        last_tracked_points = tracked_points
                        last_count = count
                        last_zone_counts = zone_counts

                        # Schedule the next inference 5 seconds later.
                        next_count_update_timestamp = (
                            video_timestamp + COUNT_UPDATE_INTERVAL
                        )

                    else:
                        # Reuse the previous result without running inference.
                        points = last_points
                        tracked_points = last_tracked_points
                        count = last_count
                        zone_counts = last_zone_counts

                        inference_ms = 0.0
                        preprocessing_ms = 0.0
                        postprocessing_ms = 0.0
                        status = (
                            status_for_count(
                                last_count,
                                args.low_max_count,
                                args.moderate_max_count,
                            )
                            if last_count is not None
                            else "WAITING FOR COUNT"
                        )
                        draw_overlay(
                            frame,
                            [],
                            frame_number,
                            timestamp_for_frame(frame_index, source_fps),
                            status,
                            marker_radius=args.marker_radius,
                            marker_points=[],
                            display_count=(
                                last_count if last_count is not None else "--"
                            ),
                            next_update_in=count_update_timer.seconds_until_due(),
                        )
                        if writer is not None:
                            writer.write(frame)
                        if show_frame(frame):
                            stopped_by_user = True
                            break
                        continue
                    tracked_points = getattr(
                        args.postprocessor,
                        "tracked_points",
                        points,
                    )
                    count = len(points)
                    last_count = count
                    zone_counts = None
                    if zone_config is not None:
                        zone_counts = zone_assigner.assign(
                            points,
                            frame.shape[1],
                            frame.shape[0],
                            frame=frame,
                        )
                        zone_aggregator.submit(zone_counts, video_timestamp)
                    status = status_for_count(
                        count,
                        args.low_max_count,
                        args.moderate_max_count,
                    )
                    draw_overlay(
                        frame,
                        points,
                        frame_number,
                        timestamp,
                        status,
                        marker_radius=args.marker_radius,
                        marker_points=tracked_points,
                        display_count=count,
                        next_update_in=count_update_timer.seconds_until_due(),
                    )
                    if writer is not None:
                        writer.write(frame)

                    processing_ms = (time.perf_counter() - frame_started) * 1000.0
                    count_stats.add(count)
                    inference_stats.add(inference_ms)
                    preprocessing_stats.add(preprocessing_ms)
                    postprocessing_stats.add(postprocessing_ms)
                    processing_stats.add(processing_ms)
                    processed_frames += 1
                    rolling_performance.add(
                        preprocessing_ms,
                        inference_ms,
                        postprocessing_ms,
                        processing_ms,
                    )
                    rolling_metrics = rolling_performance.snapshot()
                    latest_resources = resource_monitor.sample()
                    cpu_stats.add(latest_resources["cpu_percent"])
                    csv_writer.writerow({
                        "frame_number": frame_number,
                        "timestamp": timestamp,
                        "estimated_crowd_count": count,
                        "predicted_head_point_count": len(points),
                        "preprocessing_time_ms": f"{preprocessing_ms:.3f}",
                        "inference_time_ms": f"{inference_ms:.3f}",
                        "postprocessing_time_ms": f"{postprocessing_ms:.3f}",
                        "processing_time_ms": f"{processing_ms:.3f}",
                        "inference_fps": (
                            f"{rolling_metrics['inference_fps']:.3f}"
                        ),
                        "inference_throughput_fps": (
                            f"{processed_frames / max(time.perf_counter() - video_started, 1e-9):.3f}"
                        ),
                        "processing_fps": (
                            f"{rolling_metrics['processing_fps']:.3f}"
                        ),
                        "cpu_percent": f"{latest_resources['cpu_percent']:.1f}",
                        "memory_mb": f"{latest_resources['memory_mb']:.1f}",
                        "zone_occupancy_json": (
                            json.dumps(zone_counts, separators=(",", ":"))
                            if zone_counts is not None
                            else ""
                        ),
                        "total_occupancy": (
                            sum(zone_counts.values()) if zone_counts is not None else ""
                        ),
                        "published_zone_occupancy_json": (
                            json.dumps(
                                last_zone_publication["zone_counts"],
                                separators=(",", ":"),
                            )
                            if last_zone_publication is not None
                            else ""
                        ),
                        "published_total_occupancy": (
                            last_zone_publication["total"]
                            if last_zone_publication is not None
                            else ""
                        ),
                        "occupancy_window_published": zone_published_this_frame,
                    })
                    now = time.perf_counter()
                    if frame_number == 1 or now >= next_report:
                        print(
                            f"Frame {frame_number}: {count} people, "
                            f"inference {rolling_metrics['inference_ms']:.1f} ms "
                            f"({rolling_metrics['inference_fps']:.2f} FPS), "
                            f"pre/post {preprocessing_ms:.1f}/"
                            f"{postprocessing_ms:.1f} ms, "
                            f"processing {rolling_metrics['processing_fps']:.2f} FPS, "
                            f"CPU {latest_resources['cpu_percent']:.0f}%, "
                            f"RAM {latest_resources['memory_mb']:.0f} MiB"
                        )
                        while next_report <= now:
                            next_report += args.report_interval
                    if show_frame(frame):
                        stopped_by_user = True
                        break

        if writer is not None:
            writer.release()
        capture.release()
        if processed_frames == 0:
            raise RuntimeError(f"No video frames could be decoded from '{input_path}'.")
        if zone_aggregator is not None:
            update_video_zone_publication(
                zone_aggregator.close(),
                timestamp_for_frame(decoded_frames - 1, source_fps),
            )
        if (
            not args.max_frames
            and source_frames > 0
            and decoded_frames != source_frames
            and not stopped_by_user
        ):
            raise RuntimeError(
                f"Decoded {decoded_frames} frames, but the video reports "
                f"{source_frames}; refusing to publish an incomplete output."
            )

        video_processing_seconds = max(time.perf_counter() - video_started, 1e-9)
        processed_duration = decoded_frames / source_fps
        source_duration = (
            source_frames / source_fps if source_frames > 0 else processed_duration
        )
        summary = {
            "input_video": str(input_path),
            "checkpoint": str(checkpoint_path),
            **device_summary(device),
            "output_video": str(output_path) if save_video else None,
            "csv_results": str(csv_path) if save_csv else None,
            "total_processed_frames": processed_frames,
            "total_decoded_frames": decoded_frames,
            "source_frame_count": source_frames if source_frames > 0 else None,
            "average_estimated_crowd_count": count_stats.mean,
            "maximum_estimated_crowd_count": int(count_stats.maximum),
            "minimum_estimated_crowd_count": int(count_stats.minimum),
            "average_preprocessing_time_ms_per_frame": preprocessing_stats.mean,
            "average_inference_time_ms_per_frame": inference_stats.mean,
            "average_postprocessing_time_ms_per_frame": postprocessing_stats.mean,
            "average_total_processing_time_ms_per_frame": processing_stats.mean,
            "average_end_to_end_latency_ms_per_frame": processing_stats.mean,
            "display_fps": None,
            "average_processing_fps": (
                processed_frames / video_processing_seconds
                if video_processing_seconds > 0
                else 0.0
            ),
            "average_inference_throughput_fps": (
                processed_frames / video_processing_seconds
                if video_processing_seconds > 0
                else 0.0
            ),
            "average_decoded_frame_fps": (
                decoded_frames / video_processing_seconds
                if video_processing_seconds > 0
                else 0.0
            ),
            "video_processing_wall_time_seconds": video_processing_seconds,
            "average_inference_fps": (
                processed_frames * 1000.0 / inference_stats.total
                if inference_stats.total > 0
                else 0.0
            ),
            "average_model_forward_fps": (
                processed_frames * 1000.0 / inference_stats.total
                if inference_stats.total > 0
                else 0.0
            ),
            "rolling_window_frames": 30,
            "final_rolling_performance": rolling_performance.snapshot(),
            "average_cpu_percent": cpu_stats.mean,
            "memory_mb": latest_resources["memory_mb"],
            "peak_memory_mb": latest_resources["peak_memory_mb"],
            "video_duration_seconds": source_duration,
            "processed_output_duration_seconds": processed_duration,
            "source_fps": source_fps,
            "output_fps": source_fps,
            "frame_width": width,
            "frame_height": height,
            "confidence_threshold": args.threshold,
            "frame_skip": args.frame_skip,
            "channels_last": args.channels_last,
            "crowd_status_thresholds": {
                "low": f"0-{args.low_max_count}",
                "moderate": f"{args.low_max_count + 1}-{args.moderate_max_count}",
                "high": f"above {args.moderate_max_count}",
            },
            "crowd_status_note": (
                "Illustrative demonstration thresholds only; not validated "
                "safety thresholds."
            ),
            "timing_note": (
                "Inference time measures the P2PNet forward pass only. Total "
                "processing time includes frame decoding, preprocessing, model "
                "inference, postprocessing, overlay drawing, and video writing; "
                "it excludes model loading and CSV/summary bookkeeping."
            ),
            "frame_limit_applied": args.max_frames or None,
            "camera_id": zone_config["camera_id"] if zone_config is not None else None,
            "zone_occupancy": (
                last_zone_publication["zone_counts"]
                if last_zone_publication is not None
                else ({zone["name"]: 0 for zone in zone_config["zones"]} if zone_config is not None else None)
            ),
            "total_occupancy": (
                last_zone_publication["total"]
                if last_zone_publication is not None
                else (0 if zone_config is not None else None)
            ),
            "occupancy_window_seconds": (
                DEFAULT_WINDOW_SECONDS if zone_config is not None else None
            ),
            "zone_occupancy_updates": (
                zone_occupancy_updates if zone_config is not None else None
            ),
        }
        with temporary_summary.open("w", encoding="utf-8") as summary_file:
            json.dump(summary, summary_file, indent=2)

        if save_video:
            temporary_video.replace(output_path)
        if save_csv:
            temporary_csv.replace(csv_path)
        temporary_summary.replace(summary_path)
        completed = True
        print(json.dumps(summary, indent=2))
        if save_video:
            print(f"Annotated video: {output_path}")
        if save_csv:
            print(f"Frame counts CSV: {csv_path}")
        print(f"Summary: {summary_path}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display_window_created:
            cv2.destroyAllWindows()
        if not completed:
            for path in (temporary_video, temporary_csv, temporary_summary):
                if path.exists():
                    path.unlink()


if __name__ == "__main__":
    main()
