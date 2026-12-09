"""Minimal independent adapter for the existing P2PNet predictor."""

from pathlib import Path

from inference.predictor import P2PNetPredictor


_predictor = None
DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "inference.yaml"
)


def initialize_model(config=None):
    global _predictor
    if _predictor is not None:
        raise RuntimeError("Inference model is already initialized.")
    if config is None:
        import yaml

        with DEFAULT_CONFIG.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("Inference configuration must be a YAML mapping.")
    config = dict(config)
    allowed_keys = {
        "checkpoint",
        "device",
        "cpu_threads",
        "confidence_threshold",
        "max_long_edge",
        "duplicate_suppression",
        "duplicate_distance",
    }
    unknown_keys = sorted(set(config) - allowed_keys)
    if unknown_keys:
        raise ValueError(
            "Unknown inference configuration key(s): "
            + ", ".join(unknown_keys)
        )
    _predictor = P2PNetPredictor(
        checkpoint_path=config.get("checkpoint"),
        device=config.get("device", "auto"),
        threshold=config.get("confidence_threshold", 0.5),
        max_long_edge=config.get("max_long_edge", 1024),
        duplicate_suppression=config.get(
            "duplicate_suppression",
            False,
        ),
        duplicate_distance=config.get("duplicate_distance", 8.0),
        cpu_threads=config.get("cpu_threads"),
    )
    return _predictor


def predict_frame(frame, camera_id=None):
    if _predictor is None:
        return {
            "camera_id": camera_id,
            "status": "error",
            "error_code": "ModelNotInitialized",
            "error_message": "Call initialize_model(config) before predict_frame(frame).",
            "count": None,
            "detections": None,
            "inference_time_ms": 0.0,
        }
    return _predictor.predict_frame(frame, camera_id=camera_id)


def shutdown():
    global _predictor
    if _predictor is not None:
        _predictor.shutdown()
        _predictor = None
