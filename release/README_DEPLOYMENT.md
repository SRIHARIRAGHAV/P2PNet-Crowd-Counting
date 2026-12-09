# P2PNet Deployment Release

## Purpose

This release loads the existing JHU-CROWD++ fine-tuned P2PNet checkpoint for
independent frame inference and preserves the existing video, RTSP,
multi-camera, and zone-monitoring workflows. The frame adapter accepts frames
from caller-managed capture sources, including USB; only a one-frame USB
inference smoke test was performed during this handover.

## Architecture and checkpoint

- Architecture: vendored P2PNet VGG16-BN implementation under `original_repo/models/`.
- Checkpoint source:
  `outputs/finetuning_jhu/run02/checkpoints/best_mae.pth`
- Release checkpoint:
  `release/weights/p2pnet_final.pth`
- SHA-256:
  `00bc94651f78ebd6a1c0a3d6aa701cf818e1cefa6882f4cb70880a07a92c3109`
- Loading: strict state-dictionary matching; missing or incompatible weights are errors.

Do not train or regenerate this release checkpoint.

## Environment

Use the existing project virtual environment or create a CPU environment:

```powershell
py -3.13 -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv-cpu\Scripts\python.exe -m pip check
```

For CUDA, install a matching PyTorch/torchvision CUDA build before
`requirements-gpu.txt`. Explicit `cuda` requests fail if CUDA is unavailable;
`auto` selects CUDA only when available.

## Initialize and infer

```python
from integration.inference_adapter import initialize_model, predict_frame, shutdown

initialize_model()  # Reads configs/inference.yaml.
result = predict_frame(frame_bgr, camera_id="Camera 1")
shutdown()
```

Pass an override mapping to `initialize_model(config)` when the host needs
different device, thread, threshold, or resize settings.

`frame_bgr` must be a non-empty OpenCV `numpy.uint8` BGR array with shape
`(height, width, 3)`. Coordinates in detections are original-frame pixels.
Scores are the existing P2PNet softmax head-class scores. The count equals the
number of detections.

## Configuration

`configs/inference.yaml` contains the default checkpoint, device, CPU thread
count, confidence threshold, resize limit, and duplicate-suppression settings.
`configs/postprocessing_cpu.yaml` disables duplicate suppression, temporal
tracking, and count smoothing by default so each output count is the direct
number of retained detections.

Confidence threshold `0.5` preserves the existing P2PNet behavior. Duplicate
suppression remains optional and must be enabled only after frame evidence
supports it.

## Monitoring compatibility

Existing `run.py`, `predict_video.py`, `run_monitor.py`, and `inference/zones.py`
remain available. Zone JSON files under `configs/cameras/` keep their existing
format. The overall count is independent of zone-specific counts.

## Error handling and shutdown

Invalid frames and unknown camera IDs return controlled error results or
adapter errors. Inference failures do not fabricate a count. Call `shutdown()`
to release the model and clear CUDA cache when applicable.

## Tests

```powershell
.\.venv-cpu\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Run one image:

```powershell
.\.venv-cpu\Scripts\python.exe scripts\run_inference.py "dataset\crowd_counting\images\annotated\frame_0001_0.00s.jpg" --device cpu --camera-id "Camera 1"
```

## Benchmark

PyTorch benchmarking is provided by `scripts/benchmark_pytorch.py`. It does not
run ONNX work. GPU benchmark availability depends on an NVIDIA GPU and a
matching PyTorch CUDA build.

## Integration responsibility

The interface is independent of company authentication, database, dashboard,
and message-bus protocols. The receiving backend must supply those contracts.
