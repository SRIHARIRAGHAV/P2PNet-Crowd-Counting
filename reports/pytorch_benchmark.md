# PyTorch Benchmark

## Tuned CPU benchmark

The following values came from a real 5-iteration run on the release
checkpoint using four PyTorch CPU threads. One warm-up iteration preceded
timing. The input is the first actual CCTV frame with point annotations.

| Metric | Result |
|---|---:|
| Device | CPU |
| Input shape | 480 x 1038 x 3 |
| Warm-up iterations | 1 |
| Timed iterations | 5 |
| Average full-pipeline latency | 29,240.09 ms |
| Median full-pipeline latency | 28,207.38 ms |
| P95 full-pipeline latency | 31,446.61 ms |
| Full-pipeline FPS | 0.0342 |
| Average model-inference latency | 29,213.34 ms |
| Median model-inference latency | 28,184.11 ms |
| P95 model-inference latency | 31,414.55 ms |
| Model-inference FPS | 0.0342 |
| Average process CPU utilization | 84.07% (normalized across 4 logical CPUs) |
| Peak process memory | 856.79 MiB |
| GPU utilization / peak GPU memory | NOT AVAILABLE (CPU-only PyTorch) |

The frame is 1038 x 480; preprocessing preserves the existing resize policy
(maximum long edge 1024, producing a 1024 x 448 model input). Full-pipeline
time includes preprocessing, model execution, decode/filter, and JSON result
construction. Model-inference time is separately measured by the predictor.
The production video pipeline measured 68.0 ms preprocessing, 27,600.8 ms
model inference, and 17.5 ms postprocessing on its one-frame video check. The
P2PNet forward is therefore the dominant cost (over 99.6% of that measured
frame). On CPU, output tensors are already host-resident; the NumPy conversion
does not perform a device transfer. The CPU benchmark reflects this host, not
the inaccessible physical deployment camera/hardware.

- Backend: PyTorch CPU
- Checkpoint: `release/weights/p2pnet_final.pth`
- Input: `dataset/crowd_counting/images/annotated/frame_0001_0.00s.jpg`
- Maximum edge: 1024 px
- Confidence threshold: 0.50
- Warm-up: 1 iteration
- Repeated iterations: 5
- Thread sweep (separate profile, exact retained predictions): one thread
  averaged 129,232 ms full pipeline; two threads averaged 48,653 ms; four
  threads averaged 34,172 ms. The configured monitoring default is four
  threads for the measured 4-logical-CPU host. In that profile, preprocessing
  averaged 13.79 ms and decode/transfer 4.19 ms versus 34,153.96 ms model
  forward. All three thread settings returned 50 points with identical tested
  prediction signatures.
- Channels-last comparison: 28,944 ms contiguous vs 29,497 ms for the first
  channels-last run and 27,590 ms for the second. Output count stayed 50;
  numerical differences were small, but measurements were too variable to
  claim a stable speedup. The monitoring configuration therefore leaves
  `channels_last` disabled.
- ONNX/OpenVINO/dynamic-INT8: disabled

## Actual environment

Measured in `.venv-cpu`:

- Python: 3.13.17
- PyTorch: 2.14.1+cpu
- CUDA available: false
- OpenCV: 4.12.0
- NumPy: 2.2.6

