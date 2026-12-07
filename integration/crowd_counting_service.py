"""Frame-based service that reuses P2PNet loading, inference, and zone logic.

It accepts dashboard-owned frames and returns structured per-camera results.
"""

import logging
import re
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import predict_video
import run_monitor
from inference.zones import ZoneAssigner, load_camera_config
from integration.exceptions import (
    ServiceClosedError,
    ServiceInitializationError,
)
from integration.schemas import CrowdCountingResult, ZoneResult


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "monitoring.yaml"
MAX_LONG_EDGE = 1024
RTSP_URL = re.compile(r"(?:rtsps?)://[^\s\"']+", re.IGNORECASE)


def _iso_timestamp(value):
    if value is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("timestamp must be an ISO-8601 datetime string.") from error
    else:
        raise TypeError("timestamp must be a datetime, ISO-8601 string, or None.")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def _validate_frame(frame):
    if not isinstance(frame, np.ndarray):
        return "frame must be a numpy.ndarray in OpenCV BGR format."
    if frame.size == 0:
        return "frame must not be empty."
    if frame.dtype != np.uint8:
        return "frame dtype must be uint8."
    if frame.ndim != 3 or frame.shape[2] != 3:
        return "frame shape must be height x width x 3 (BGR)."
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        return "frame height and width must be positive."
    return None


def _safe_error(error):
    message = RTSP_URL.sub("<redacted RTSP URL>", str(error))
    return f"{type(error).__name__}: {message}"


class CrowdCountingService:
    """Load one P2PNet model and process frames supplied by an external pipeline.

    Frames use the existing OpenCV BGR uint8 convention. Inference is
    serialized across callers because the shared model is not assumed to be
    thread-safe.
    """

    def __init__(
        self,
        config_path=DEFAULT_CONFIG,
        logger=None,
        max_long_edge=MAX_LONG_EDGE,
    ):
        self.logger = logger if logger is not None else logging.getLogger(
            "p2pnet.integration"
        )
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = Path(__file__).resolve().parents[1] / self.config_path
        if type(max_long_edge) is not int or max_long_edge < 128:
            raise ValueError("max_long_edge must be an integer of at least 128.")
        self.max_long_edge = max_long_edge
        self._lock = threading.Lock()
        self._closed = False

        try:
            self.config = run_monitor.load_monitoring_config(
                self.config_path,
                resolve_camera_urls=False,
                validate_mode_inputs=False,
            )
        except (OSError, ValueError, RuntimeError, TypeError) as error:
            raise ServiceInitializationError(
                f"Could not initialize crowd-counting configuration: {error}"
            ) from error

        self.threshold = self.config["inference"]["threshold"]
        self.device = self.config["model"]["device"]
        self.cameras = {
            camera["camera_id"]: camera
            for camera in self.config["cameras"]
        }
        try:
            self._model = predict_video.load_model(
                self.config["model"]["checkpoint"],
                self.device,
                output_fn=self.logger.info,
            )
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            raise ServiceInitializationError(
                "Could not load the configured P2PNet model: "
                f"{_safe_error(error)}"
            ) from error

        self._zone_assigners = {}
        self._zone_status = {}
        zone_directory = self.config["monitoring"]["zone_config_dir"]
        for camera_id in self.cameras:
            try:
                camera_config = load_camera_config(zone_directory, camera_id)
                if camera_config is not None and camera_config["zones"]:
                    self._zone_assigners[camera_id] = ZoneAssigner(camera_config)
            except ValueError as error:
                self._zone_assigners[camera_id] = None
                self._zone_status[camera_id] = "invalid_configuration"
                self.logger.warning(
                    "Camera %s zone configuration is unavailable: %s",
                    camera_id,
                    error,
                )
                continue
            if camera_config is None or not camera_config["zones"]:
                self._zone_assigners[camera_id] = None
                self._zone_status[camera_id] = "unavailable"
                self.logger.warning(
                    "Camera %s has no usable polygon zone configuration.",
                    camera_id,
                )
                continue
            self._zone_status[camera_id] = "available"

    def _result(
        self,
        camera_id,
        timestamp,
        *,
        success,
        crowd_count=None,
        processing_time_ms=None,
        inference_time_ms=None,
        zone_results=None,
        zone_status="unavailable",
        error=None,
    ) -> CrowdCountingResult:
        return {
            "success": success,
            "camera_id": camera_id,
            "timestamp": timestamp,
            "crowd_count": crowd_count,
            "threshold": float(self.threshold),
            "processing_time_ms": processing_time_ms,
            "inference_time_ms": inference_time_ms,
            "zone_results": zone_results,
            "zone_status": zone_status,
            "status": "success" if success else "error",
            "error": error,
        }

    def process_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        timestamp: datetime | str | None = None,
    ) -> CrowdCountingResult:
        """Infer one BGR frame and return a JSON-serializable result dictionary.

        Invalid frames and unknown camera IDs return ``success=False`` results.
        Timestamp type/format errors raise ``TypeError`` or ``ValueError``;
        calls after :meth:`close` raise ``ServiceClosedError``. Inference
        failures return an error result with no fabricated count.
        """
        if not isinstance(camera_id, str):
            raise TypeError("camera_id must be a string.")
        frame_error = _validate_frame(frame)

        with self._lock:
            if self._closed:
                raise ServiceClosedError("CrowdCountingService has been shut down.")
            result_timestamp = _iso_timestamp(timestamp)
            if camera_id not in self.cameras:
                return self._result(
                    camera_id,
                    result_timestamp,
                    success=False,
                    error=f"Unknown camera ID '{camera_id}'.",
                )
            if frame_error is not None:
                return self._result(
                    camera_id,
                    result_timestamp,
                    success=False,
                    error=frame_error,
                    zone_status=self._zone_status[camera_id],
                )

            started = time.perf_counter()
            try:
                points, inference_ms, _, _ = predict_video.prepare_and_infer(
                    frame,
                    self._model,
                    self.threshold,
                    self.max_long_edge,
                )
                crowd_count = int(len(points))
            except (
                RuntimeError,
                ValueError,
                TypeError,
                IndexError,
                cv2.error,
            ) as error:
                safe_error = _safe_error(error)
                self.logger.warning(
                    "Inference failed for camera %s: %s",
                    camera_id,
                    safe_error,
                )
                return self._result(
                    camera_id,
                    result_timestamp,
                    success=False,
                    processing_time_ms=(
                        time.perf_counter() - started
                    ) * 1000.0,
                    zone_status=self._zone_status[camera_id],
                    error=safe_error,
                )

            assigner = self._zone_assigners[camera_id]
            zone_status = self._zone_status[camera_id]
            zone_results: list[ZoneResult] | None = None
            if assigner is not None:
                try:
                    counts = assigner.assign(
                        points,
                        frame.shape[1],
                        frame.shape[0],
                        frame=frame,
                    )
                    zone_results = [
                        {"zone_name": name, "count": int(count)}
                        for name, count in counts.items()
                    ]
                except (
                    RuntimeError,
                    ValueError,
                    TypeError,
                    IndexError,
                    cv2.error,
                ) as error:
                    self.logger.warning(
                        "Zone assignment failed for camera %s: %s",
                        camera_id,
                        _safe_error(error),
                    )
                    zone_status = "invalid_result"

            return self._result(
                camera_id,
                result_timestamp,
                success=True,
                crowd_count=crowd_count,
                processing_time_ms=(time.perf_counter() - started) * 1000.0,
                inference_time_ms=float(inference_ms),
                zone_results=zone_results,
                zone_status=zone_status,
            )

    def process_frames(
        self,
        frames: Mapping[str, np.ndarray],
        timestamp: datetime | str | None = None,
    ) -> dict[str, CrowdCountingResult]:
        """Process a bounded mapping of camera IDs to frames, one at a time."""
        if not isinstance(frames, Mapping):
            raise TypeError("frames must map camera IDs to numpy.ndarray frames.")
        result_timestamp = _iso_timestamp(timestamp)
        return {
            camera_id: self.process_frame(
                frame,
                camera_id,
                timestamp=result_timestamp,
            )
            for camera_id, frame in frames.items()
        }

    def close(self) -> None:
        """Release the shared model reference; safe to call more than once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._zone_assigners.clear()
            self._model = None
            if self.device.type == "cuda":
                predict_video.torch.cuda.empty_cache()

    def __enter__(self):
        if self._closed:
            raise ServiceClosedError("CrowdCountingService has been shut down.")
        return self

    def __exit__(self, _exception_type, _exception, _traceback):
        self.close()
        return False
