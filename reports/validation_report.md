# P2PNet Validation Report

## Checkpoint validation

- Source: `outputs/finetuning_jhu/run02/checkpoints/best_mae.pth`
- Release: `release/weights/p2pnet_final.pth`
- SHA-256: `00bc94651f78ebd6a1c0a3d6aa701cf818e1cefa6882f4cb70880a07a92c3109`
- Source and release checksums match.
- Real strict CPU loading and frame inference passed.

## False-positive controls

The existing softmax head score is retained. Confidence thresholding remains
configurable and defaults to `0.5`, preserving the existing threshold.
Duplicate suppression is implemented but disabled by default. Temporal tracking
and count smoothing are disabled by default in the PyTorch postprocessing
configuration, preserving direct retained-detection counts.

### Labeled CCTV threshold sweep

The project has 16 image/point-annotation pairs sampled one second apart from
a recorded CCTV clip. All frames are 1038 x 480, and annotation line counts
match the supplied count labels (969 labeled points in total). The actual
release checkpoint was run once per frame at the existing 1024-pixel maximum
edge. Predictions were evaluated with a one-to-one minimum-distance assignment
at 15-pixel tolerance; a 10/20-pixel tolerance sensitivity is also recorded
below. Metrics are aggregate across the 16 frames.

| Threshold | Detections | TP | FP | FN | Precision | Recall | F1 | Count MAE | Count RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 1412 | 756 | 656 | 213 | 0.535 | 0.780 | 0.635 | 27.69 | 29.29 |
| 0.35 | 1188 | 713 | 475 | 256 | 0.600 | 0.736 | 0.661 | 13.69 | 15.77 |
| **0.50** | **925** | **631** | **294** | **338** | **0.682** | **0.651** | **0.666** | **8.88** | **10.56** |
| 0.65 | 714 | 533 | 181 | 436 | 0.746 | 0.550 | 0.633 | 15.94 | 18.11 |
| 0.80 | 494 | 402 | 92 | 567 | 0.814 | 0.415 | 0.550 | 29.69 | 30.57 |
| 0.90 | 316 | 277 | 39 | 692 | 0.877 | 0.286 | 0.431 | 40.81 | 41.44 |

At 15-pixel matching tolerance, threshold 0.50 had the best F1 and count MAE
among the tested values. At 0.50, F1 was 0.606/0.666/0.692 at tolerances of
10/15/20 pixels, respectively. Higher thresholds reduce false positives but
also reduce recall and worsen count error. Therefore, 0.50 is retained as the
default; this small clip sample does not establish a generally optimal
deployment threshold.

## Zone compatibility

The existing `inference/zones.py`, camera JSON configuration, and zone
assigners remain in use. The integration service keeps overall frame counts
independent of zone counts. A real labeled frame processed through
`CrowdCountingService` returned overall count 49 and the saved Camera 1 zone
counts 22 and 12. Camera 1 is the only camera with a saved zone JSON;
Camera 2-4 zone-specific output is therefore not verified.

## Hardware

- CPU verified in `.venv-cpu`: PyTorch `2.14.1+cpu`, OpenCV `4.12.0`,
  NumPy `2.2.6`.
- CPU host: Intel64 Family 6 Model 140, 4 logical processors.
- CUDA: **NOT RUN**; both available benchmark/test environments use
  CPU-only PyTorch and `torch.cuda.is_available()` is false.
- USB: camera index 0 opened and returned one 640 x 480 frame. The default
  YAML configuration loaded the release checkpoint and completed CPU
  inference successfully; result count was zero and all returned coordinates
  (none) satisfied bounds validation. This is a one-frame smoke test, not
  sustained-stream or accuracy validation.
- Recorded video: a representative one-frame run on
  `dataset/video/park_video.mp4` completed at 1038 x 480 with 59 detections.
  Camera 1 zone service was separately exercised on a labeled CCTV frame.
- RTSP live stream: **NOT RUN**. RTSP path tests in the full unit suite pass,
  but they do not prove connectivity, credentials, reconnect behavior, or
  live-stream stability.
- The camera JSON declares a 2532 x 1170 reference frame, while the available
  labeled CCTV video is 1038 x 480. The physical deployment camera was not
  accessible, so its live resolution/performance remain unverified. Current
  1038 x 480 and USB results are not substitutes for the intended deployment
  hardware benchmark.

### Manual deployment verification commands

From the project root, after installing the supported dependencies and
setting a valid RTSP URL in the environment (do not put credentials in a
tracked config file):

```powershell
$env:CAMERA_1_RTSP_URL = "rtsp://<user>:<password>@<host>:554/<stream>"
.\.venv-cpu\Scripts\python.exe predict_video.py --mode rtsp --source-env CAMERA_1_RTSP_URL --duration 60 --no-display --camera-id "Camera 1" --checkpoint release/weights/p2pnet_final.pth --device cpu
```

For the GPU acceptance run on the intended CUDA host, use its matching
PyTorch CUDA environment and a real labeled frame:

```powershell
.\.venv-cuda\Scripts\python.exe scripts/run_inference.py "dataset\crowd_counting\images\annotated\frame_0001_0.00s.jpg" --device cuda --camera-id "Camera 1"
```

The USB index-0 one-frame inference was run manually during this review.
`check_camera.py` can be used to enumerate indices and confirm one frame can
be read, but it does not validate sustained capture or zone association.

## Test results

- **PASS:** final supported-environment full suite: 178 tests and 18
  subtests; Python compilation for the modified release modules; checkpoint
  source/release SHA-256 comparison; default-YAML real frame inference.
- **FAIL:** none in the final supported-environment run.
- **NOT RUN:** CUDA tests, live RTSP, long-duration USB capture, and the
  actual deployment machine/camera acceptance suite.
- The legacy `.venv` is Python 3.7.9 and lacks pytest and PyYAML, so it was
  not used for final acceptance. The earlier portable-path failure was
  traced to a developer-specific absolute dataset path in the finetuning
  config; configuration and test now use a repository-relative path. A
  pytest module import collision was resolved with a unique test filename;
  no test coverage was removed.
