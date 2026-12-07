This document defines the Python frame-service contract for dashboard
integration without changing the project's standalone capture workflows.

# Dashboard frame integration

This guide describes the framework-independent Python API that accepts frames
from an external dashboard pipeline and returns structured P2PNet predictions.
It supplements the standalone video and RTSP workflows; it does not start a
server or take ownership of camera connections.

## Architecture

`integration.CrowdCountingService` loads the checkpoint once using
`predict_video.load_model`, resolves the configured device and threshold from
`configs/monitoring.yaml`, and calls the existing
`predict_video.prepare_and_infer` for each supplied frame. It uses
`inference.zones.ZoneAssigner` with the polygon annotation belonging to that
exact camera ID. Monitoring groups only determine which cameras belong to a
live dashboard group; they are not polygon zones.

The service accepts frames already acquired by the calling pipeline. It does
not open RTSP URLs, make network connections, render a dashboard, write video
or CSV files, or print per-frame results. The existing `python run.py`,
`predict_video.py`, and `run_monitor.py` standalone workflows remain separate.

## Requirements and configuration

Install the project's normal inference dependencies from `requirements.txt`
and install a compatible CPU or CUDA PyTorch build as described in the
repository setup documentation. The service uses the same OpenCV, PyTorch,
PyYAML, checkpoint, and model dependencies as the existing inference code.

Pass the existing `configs/monitoring.yaml` file (or another file in that
schema) to the service. It must contain a valid `model.checkpoint`,
`model.device`, `inference.threshold`, camera identifiers, and
`monitoring.zone_config_dir`. Camera IDs and polygon JSON files use the
existing camera configuration format. The frame-based service does not require
RTSP environment variables, a recorded-video file, or video output paths.
It recognizes all cameras in the YAML, including disabled live-stream entries,
because the caller manages frame acquisition.

The frame interface requires an OpenCV-style `numpy.ndarray`: non-empty,
`uint8`, BGR, shape `(height, width, 3)`. Convert RGB or other source formats
in the caller before invoking it.

## Initialize and process frames

```python
import logging

from integration import CrowdCountingService

logger = logging.getLogger("company.dashboard.crowd_counting")
service = CrowdCountingService(
    config_path="configs/monitoring.yaml",
    logger=logger,
)

# `frame_bgr` is supplied by the dashboard's own camera or video pipeline.
result = service.process_frame(frame_bgr, camera_id="Camera 1")
```

Different cameras are processed with their own identifiers and cached polygon
configuration:

```python
results = service.process_frames({
    "Camera 1": entrance_frame_bgr,
    "Camera 2": lobby_frame_bgr,
})
entrance_result = results["Camera 1"]
lobby_result = results["Camera 2"]
```

`process_frames` processes only the supplied mapping and does so sequentially;
it creates no background workers or frame backlog. An optional timestamp can
be passed to either method as a `datetime` or ISO-8601 string. Missing
timestamps are generated in UTC. `max_long_edge` is an optional positive
integer (minimum 128) accepted at initialization; it defaults to the existing
inference pipeline's 1024-pixel limit.

## Response schema

Both methods return JSON-serializable dictionaries. A successful response has
this shape:

```json
{
  "success": true,
  "camera_id": "Camera 1",
  "timestamp": "2026-12-07T05:30:00+00:00",
  "crowd_count": 2,
  "threshold": 0.5,
  "processing_time_ms": 15.08,
  "inference_time_ms": 14.72,
  "zone_results": [
    {"zone_name": "Entry", "count": 1},
    {"zone_name": "Lobby", "count": 1}
  ],
  "zone_status": "available",
  "status": "success",
  "error": null
}
```

`crowd_count` is the number of filtered P2PNet head points returned by the
existing inference pipeline; it is not the sum of zone counts. Each
`zone_results` count uses the existing first-matching-polygon assignment,
camera-specific exclusion and calibration behavior. A supported zero count is
reported as a zone entry with `count: 0`.

When that camera has no polygon file, or its zone configuration cannot be
loaded, `zone_results` is `null` rather than an empty list or a fabricated
zero. `zone_status` is respectively `unavailable` or
`invalid_configuration`. On a frame validation or inference failure,
`success` is false and `status` is `error`. Validation failures have null
count and timing fields; inference failures have a null count and
`inference_time_ms`, with measured elapsed time in `processing_time_ms`.
`processing_time_ms` measures the complete processing call, while
`inference_time_ms` is the model-forward timing returned by the existing
inference helper. A zone-assignment failure leaves the valid crowd count
intact and sets `zone_status` to `invalid_result`. No images, tensors, model
objects, or RTSP credentials appear in results.

## Errors and lifecycle

Invalid frame format and unknown camera IDs return structured failure
responses. A model/inference operational error also returns a failure response
without a count; it is recorded through the supplied Python logger. A
non-string camera ID or malformed timestamp raises `TypeError` or `ValueError`.
Configuration, checkpoint, or model initialization failures raise
`ServiceInitializationError`. Calling the service after shutdown raises
`ServiceClosedError`.

Use the context manager where practical, or call `close()` when the pipeline
stops. `close()` is idempotent and waits for active inference before releasing
the shared model and zone assigners:

```python
with CrowdCountingService("configs/monitoring.yaml") as service:
    result = service.process_frame(frame_bgr, "Camera 1")
```

Concurrent calls are safe: one shared model is protected by a lock, and
inference calls are serialized. The integration does not make one model per
camera. The caller should apply its own bounded scheduling/backpressure policy
and avoid retaining stale frames.

## Standalone RTSP workflow

If this project owns RTSP capture, use the existing standalone
`python run.py` live mode or `python run_monitor.py`. Those workflows read the
configured camera URLs, reconnect to cameras, display the multi-camera
dashboard, and print periodic terminal reports. The frame-based integration
deliberately does none of those tasks, avoiding duplicate RTSP connections
when the company dashboard already owns capture.
