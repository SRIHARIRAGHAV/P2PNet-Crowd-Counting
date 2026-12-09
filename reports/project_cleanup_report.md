# Project Cleanup and Handover Report

## Final status

This handover is **not production-approved**. The protected checkpoint loads
and works on CPU, but CPU throughput is far below real time, CUDA and RTSP
hardware have not been verified, and the intended deployment camera and host
were not available. One USB camera in the current workstation was tested for
one frame only.

## Final project structure

The tree below includes all project code, configuration, tests, and release
reports. Large datasets, model outputs, checkpoints, and virtual environments
are listed by retained directory rather than expanded into potentially
thousands of payload files.

```text
P2PNet/
|-- .vscode/settings.json
|-- .gitattributes
|-- .gitignore
|-- README.md
|-- annotate_zones.py
|-- check_camera.py
|-- predict_video.py
|-- prepare_jhu_batch.py
|-- run.py
|-- run_monitor.py
|-- test_inference.py
|-- requirements.txt
|-- requirements-cpu.txt
|-- requirements-gpu.txt
|-- requirements-onnx.txt
|-- requirements-onnx.txt
|-- configs/
|   |-- README.md
|   |-- cameras/Camera-1-bd11c6989d91.json
|   |-- finetune_jhu.yaml
|   |-- inference.yaml
|   |-- inference_test.yaml
|   |-- monitoring.yaml
|   |-- postprocessing_cpu.yaml
|   |-- rtsp.example.json
|   `-- video.example.json
|-- docs/
|   |-- DASHBOARD_INTEGRATION.md
|   |-- LICENSING_AND_PUBLISHING.md
|   `-- jhu-crowd-finetuning.md
|-- evaluation/
|   |-- evaluate_counts.py
|   `-- false_positive_analysis.py
|-- inference/
|   |-- device.py
|   |-- onnx_backend.py
|   |-- performance.py
|   |-- postprocessing.py
|   |-- predictor.py
|   |-- run_frames.py
|   `-- zones.py
|-- integration/
|   |-- __init__.py
|   |-- crowd_counting_service.py
|   |-- exceptions.py
|   |-- inference_adapter.py
|   `-- schemas.py
|-- original_repo/
|   |-- LICENSE
|   |-- README.md
|   |-- requirements.txt
|   |-- engine.py
|   |-- finetune_jhu.py
|   |-- run_test.py
|   |-- train.py
|   |-- crowd_datasets/
|   |-- models/
|   |-- util/
|   |-- vis/
|   `-- weights/
|-- pose_estimation/live_usb.py
|-- preprocessing/
|   |-- prepare_jhu_crowd.py
|   |-- prepare_p2pnet_lists.py
|   `-- validate_crowd_dataset.py
|-- release/
|   |-- README_DEPLOYMENT.md
|   `-- weights/p2pnet_final.pth
|-- reports/
|   |-- project_cleanup_report.md
|   |-- pytorch_benchmark.md
|   `-- validation_report.md
|-- scripts/
|   |-- benchmark_cpu.py
|   |-- benchmark_onnx.py
|   |-- benchmark_pytorch.py
|   |-- export_onnx.py
|   |-- profile_video.py
|   |-- run_inference.py
|   |-- setup_cpu_linux.sh
|   |-- setup_cpu_windows.ps1
|   `-- setup_gpu_linux.sh
|-- tests/
|   |-- test_annotate_zones.py
|   |-- test_false_positive_analysis.py
|   |-- test_frame_inference.py
|   |-- test_integration.py
|   |-- test_integration_service.py
|   |-- test_jhu_finetune.py
|   |-- test_model_loading.py
|   |-- test_multicamera_dashboard.py
|   |-- test_onnx_inference.py
|   |-- test_postprocessing.py
|   |-- test_rtsp_support.py
|   |-- test_run.py
|   |-- test_run_monitor.py
|   |-- test_terminal_zone_monitor.py
|   |-- test_video_inference.py
|   `-- test_zones.py
|-- Selected_Model/{dataset/, model/, models/, scripts/, tests/, utils/}
|-- checkpoints/README.md
|-- dataset/{crowd_counting/, frames/, JHU-CROWD++/, video/, _incoming/}
|-- outputs/{cpu_benchmark/, cpu_profile/, cpu_profile_resolution/,
|            cpu_profile_threads/, crowd_video/, evaluation/,
|            finetuning_jhu/, jhu_test_evaluation/, logs/, onnx/,
|            park_video/, pose_testing/, predictions/, rtsp/,
|            smoke_video/, visualizations/}
|-- runs/pose/
|-- weights/pose/
|-- .venv/, .venv-cpu/, .venv-pose/, .venv-py313/, venv/
`-- original_repo/.venv/
```

`.git/` and virtual-environment internals are intentionally excluded from the
tree. Dataset, historical model/output payloads, and the above environment
folders were retained, not cleaned or moved.

## Files created, modified, and retained

The worktree already contained changes and untracked release/integration
content before this final review; there is no clean baseline from which to
attribute every change to this correction. The following is the complete
changed/untracked path set observed at final review, grouped by Git status.

### Modified tracked paths

`.gitignore`, `README.md`, `configs/finetune_jhu.yaml`,
`configs/inference_test.yaml`, `configs/monitoring.yaml`,
`configs/rtsp.example.json`, `configs/video.example.json`,
`docs/jhu-crowd-finetuning.md`, `inference/performance.py`,
`inference/run_frames.py`, `predict_video.py`, `run.py`, `run_monitor.py`,
`scripts/benchmark_cpu.py`, `test_inference.py`,
`tests/test_jhu_finetune.py`, `tests/test_rtsp_support.py`,
`tests/test_run_monitor.py`, and `tests/test_video_inference.py`.

### Untracked project paths retained

`check_camera.py`, `configs/cameras/Camera-1-bd11c6989d91.json`,
`configs/inference.yaml`, `configs/postprocessing_cpu.yaml`,
`inference/onnx_backend.py`, `inference/postprocessing.py`,
`inference/predictor.py`, `integration/inference_adapter.py`,
`pose_estimation/live_usb.py`, `release/README_DEPLOYMENT.md`,
`release/weights/p2pnet_final.pth`, `reports/project_cleanup_report.md`,
`reports/pytorch_benchmark.md`, `reports/validation_report.md`,
`requirements-onnx.txt`, `scripts/benchmark_onnx.py`,
`scripts/benchmark_pytorch.py`, `scripts/export_onnx.py`,
`scripts/profile_video.py`, `scripts/run_inference.py`,
`tests/test_frame_inference.py`, `tests/test_integration.py`,
`tests/test_model_loading.py`, `tests/test_onnx_inference.py`, and
`tests/test_postprocessing.py`.

The predictor was consolidated onto the existing loader, preprocessing, and
decoder in `predict_video.py`. The temporary duplicate
`inference/model_loader.py` was deleted for that reason. The new
`tests/test_inference.py` was renamed to `tests/test_frame_inference.py`
because the repository already has a root `test_inference.py`, which caused
pytest import-name collision.

## Deletion and archival log

The monitoring default remains at four CPU threads based on the measured
thread sweep. The channels-last experiment was inconclusive and
`configs/monitoring.yaml` explicitly disables it.

No datasets, model checkpoints, ONNX files, training source, camera JSON,
zone annotations, licenses, or other content-bearing user files were deleted
or archived. No archive operation occurred.

Removed only known-generated, task-created content:

- `inference/model_loader.py`: duplicate loader, replaced by reuse of the
  existing `predict_video.py` implementation.
- `outputs/release_verification/park_video_summary.json`: temporary
  one-frame verification result; its measurements are preserved in the
  benchmark report.
- Empty `outputs/release_verification/` directory after removing that file.
- Generated `.pytest_cache/`, root `__pycache__/`, and Python
  `__pycache__/` directories under `tests/`, `scripts/`, `original_repo/`,
  `original_repo/util/`, `original_repo/models/`,
  `original_repo/crowd_datasets/`, `integration/`, `inference/`, and
  `evaluation/`. These are regenerable test/runtime artifacts. Virtual
  environments were excluded.

## Duplicate code, dependencies, and protected assets

- The independent frame adapter now delegates to the canonical PyTorch
  loader, preprocessor, decoder, and point-coordinate scaling.
- Existing video, RTSP, service, and zone paths remain present.
- No runtime dependency was added for this correction; existing package
  manifests were retained.
- The P2PNet architecture, original training source, release checkpoint,
  source checkpoint, and ONNX files/implementation were preserved.
- Source and release checkpoint SHA-256 values match:
  `00bc94651f78ebd6a1c0a3d6aa701cf818e1cefa6882f4cb70880a07a92c3109`.

## Verification snapshot

- Supported test environment: Python 3.13.17, PyTorch 2.14.1+cpu,
  CUDA unavailable. Full suite: **178 passed, 18 subtests passed**.
- The prior path-related test failure exposed a developer-specific absolute
  dataset path in `configs/finetune_jhu.yaml`; the config and assertion now
  use the project-relative dataset path. The inference-test module-name
  collision was resolved by giving the new file a unique name, preserving
  coverage.
- Real default-YAML adapter inference: checkpoint loaded strictly; CPU,
  four threads; 1038 x 480 labeled CCTV frame returned 49 valid detections.
- USB: camera index 0 returned one 640 x 480 frame; CPU inference succeeded
  with zero detections. No labels were available for accuracy validation.
- Recorded video: a representative 1038 x 480 frame completed end-to-end;
  separate stage timing is in `reports/pytorch_benchmark.md`.
- Camera 1 zone service previously processed a labeled frame: total count
  49, two zone counts 22 and 12. Camera 2-4 have no saved zone annotation.
- Physical RTSP and CUDA tests: **NOT RUN**.
- CPU benchmark and threshold validation details are in
  `reports/pytorch_benchmark.md` and `reports/validation_report.md`.

## Remaining acceptance blockers

CPU inference is not real-time. The actual intended deployment machine and
live CCTV resolution are unavailable. CUDA checkpoint/inference/memory
stability, physical RTSP behavior, sustained USB stream behavior, and the
unconfigured Camera 2-4 zones remain unverified. Do not mark this project
production-ready until those deployment-specific checks pass.
