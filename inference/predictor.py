"""Independent P2PNet frame-prediction interface."""

import math
import time
from pathlib import Path

import numpy as np
import torch

from inference.postprocessing import confidence_filter
import predict_video


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "release" / "weights" / "p2pnet_final.pth"


class P2PNetPredictor:
    def __init__(
        self,
        checkpoint_path=None,
        device="auto",
        threshold=0.5,
        max_long_edge=1024,
        duplicate_suppression=False,
        duplicate_distance=8.0,
        cpu_threads=None,
    ):
        if not isinstance(threshold, (int, float)):
            raise TypeError("threshold must be numeric.")
        threshold = float(threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be finite and between 0 and 1.")
        if type(max_long_edge) is not int or max_long_edge < 32:
            raise ValueError("max_long_edge must be an integer of at least 32.")
        if not isinstance(duplicate_suppression, bool):
            raise TypeError("duplicate_suppression must be a boolean.")
        duplicate_distance = float(duplicate_distance)
        if not math.isfinite(duplicate_distance) or duplicate_distance < 0:
            raise ValueError("duplicate_distance must be finite and non-negative.")
        if cpu_threads is not None and (
            type(cpu_threads) is not int or cpu_threads < 1
        ):
            raise ValueError("cpu_threads must be a positive integer or None.")

        self.threshold = threshold
        self.max_long_edge = max_long_edge
        self.duplicate_suppression = duplicate_suppression
        self.duplicate_distance = duplicate_distance
        self.device = predict_video.resolve_device(str(device))
        checkpoint_path = Path(checkpoint_path or DEFAULT_CHECKPOINT)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"P2PNet checkpoint does not exist: {checkpoint_path}"
            )
        self.model = predict_video.load_model(checkpoint_path, self.device)
        self.cpu_threads = cpu_threads
        if self.device.type == "cpu" and cpu_threads is not None:
            torch.set_num_threads(cpu_threads)

    def predict_frame(self, frame, camera_id=None):
        started = time.perf_counter()
        try:
            if not isinstance(frame, np.ndarray):
                raise TypeError("frame must be an OpenCV BGR numpy.ndarray.")
            if frame.size == 0:
                raise ValueError("frame must not be empty.")
            if frame.dtype != np.uint8:
                raise TypeError("frame dtype must be uint8.")
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("frame shape must be height x width x 3 (BGR).")

            samples, original_size, resized_size = (
                predict_video.prepare_frame_tensor(
                    frame,
                    self.max_long_edge,
                    self.device,
                )
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            started_inference = time.perf_counter()
            with torch.inference_mode():
                outputs = self.model(samples)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            inference_ms = (time.perf_counter() - started_inference) * 1000.0

            points, scores = predict_video.valid_prediction_points_and_scores(
                outputs,
                0.0,
                original_size,
                resized_size,
            )
            raw_count = len(points)
            points, scores = confidence_filter(
                points,
                scores,
                self.threshold,
            )
            before_suppression_count = len(points)
            if self.duplicate_suppression:
                from inference.postprocessing import duplicate_suppression
                points, scores = duplicate_suppression(
                    points,
                    scores,
                    distance=self.duplicate_distance,
                )

            detections = [
                {
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "score": float(score),
                }
                for point, score in zip(points, scores)
            ]
            return {
                "camera_id": camera_id,
                "count": len(detections),
                "detections": detections,
                "inference_time_ms": float(inference_ms),
                "status": "success",
                "raw_count": int(raw_count),
                "before_suppression_count": int(before_suppression_count),
                "active_confidence_threshold": float(self.threshold),
                "detections_excluded": int(raw_count - len(detections)),
            }
        except (RuntimeError, ValueError, TypeError, IndexError) as error:
            return {
                "camera_id": camera_id,
                "status": "error",
                "error_code": type(error).__name__,
                "error_message": str(error),
                "count": None,
                "detections": None,
                "inference_time_ms": (
                    time.perf_counter() - started
                ) * 1000.0,
            }

    def shutdown(self):
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
