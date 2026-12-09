This repository packages P2PNet crowd counting with reusable inference,
camera-zone monitoring, dataset preparation, and model-evaluation tools.

# P2PNet Crowd Counting

This project packages the existing Tencent P2PNet implementation with image,
prerecorded-video, and live RTSP inference helpers. It predicts individual head
points and counts the valid points in each frame. The P2PNet architecture and
trained checkpoint are not replaced or retrained by the inference commands.

> **Use and licensing:** The upstream P2PNet license restricts use and
> redistribution to academic research. JHU-CROWD++ has separate academic and
> non-commercial restrictions. There is no project-wide license for this
> repository. Read [licensing and publishing notes](docs/LICENSING_AND_PUBLISHING.md)
> before use or publication; this is not legal advice.

## Features

- Original P2PNet VGG16-based point-prediction architecture and strict
  checkpoint loading.
- CPU inference, automatic CPU/CUDA selection, and explicit CUDA selection
  when supported by the installed PyTorch build and NVIDIA hardware.
- Image inference and count evaluation.
- MP4/AVI/MOV prerecorded-video inference with point overlays and CSV/JSON
  reports.
- RTSP/RTSPS inference through OpenCV's FFmpeg backend, latest-frame
  acquisition, bounded timeouts, finite reconnection, optional annotated MP4
  recording, and frame reports.
- Aspect-ratio-preserving live display with configurable dimensions. Recording
  retains source-frame dimensions independently of display resizing.
- JSON examples for video and RTSP options. Camera URLs and credentials are
  supplied locally through environment variables, not committed config.
- Single-command video or YAML-based multi-camera RTSP operation through
  `run.py`, with reusable `run_monitor.py` and `predict_video.py` CLIs.
- Camera-specific polygon zones, exclusion masks, optional ground-plane
  homography, and four-second median occupancy publication. These functions
  are optional and do not alter model weights or inference architecture.

The software reports measured processing speed; it does not guarantee
real-time performance or provide safety monitoring. LOW/MODERATE/HIGH count
bands are demonstration thresholds, not validated safety limits.

## Project layout

```text
P2PNet/
  configs/                 Example inference JSON
  checkpoints/             Checkpoint download and verification instructions
  dataset/                 Dataset placement notes and retained manifests
  docs/                    Licensing and publication checklist
  evaluation/              Count evaluation and reports
  inference/               Device selection, image inference, and metrics
  original_repo/            Upstream P2PNet model, training and license
  preprocessing/            Dataset validation and list-generation scripts
  inference/zones.py        Camera configs, polygon assignment, calibration and aggregation
  scripts/                 CPU setup and reproducible benchmark scripts
  tests/                   RTSP/display/configuration unit tests
  annotate_zones.py         Local snapshot/video-frame zone annotation
  predict_video.py          Prerecorded video and RTSP inference
  requirements*.txt         Common, CPU, and CUDA dependency setup
```

The raw datasets, local video files, model checkpoints, virtual environments,
and generated results are intentionally excluded from Git by default. The
provided park video and image examples are not included in a clone.

### Run the configured application

Edit `mode` and the relevant settings in `configs/monitoring.yaml`, then run:

```bash
python run.py
```

In `video` mode the configured recorded video is counted, annotated, and
written to the configured output paths. In `live` mode the launcher opens the
selected monitoring group's cameras together in a dashboard. Configure RTSP
URLs through the environment-variable references in the YAML; camera
credentials are not stored or printed. Camera zone JSON files must exist under
the configured `monitoring.zone_config_dir`. `run_monitor.py` and
`predict_video.py` remain available for advanced CLI use.

## Tested environment and requirements

The dependency pins include Python 3.10-compatible Linux wheels, so Ubuntu
Python 3.10.x can install and run CPU inference. The current pins also support
Python 3.13. Python 3.10 on Ubuntu has not been executed in this workspace;
validate checkpoint loading and inference on the target machine before
deployment. CUDA inference, full training, and access to a physical RTSP
camera are not claimed as verified. Dependencies are split so that GPU setup
does not silently replace a CUDA-enabled PyTorch build:

- `requirements.txt`: shared NumPy, SciPy, Matplotlib, Pillow, OpenCV, and
  TensorBoardX dependencies.
- `requirements-cpu.txt`: shared dependencies plus CPU-only PyTorch and
  torchvision wheels.
- `requirements-gpu.txt`: shared dependencies only. Install CUDA-compatible
  PyTorch and torchvision separately first.

### CPU setup on Windows

From the project directory in PowerShell:

```powershell
.\scripts\setup_cpu_windows.ps1
.\.venv-cpu\Scripts\python.exe -m pip check
.\.venv-cpu\Scripts\python.exe -c "import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__, torch.cuda.is_available())"
```

The last command should report a CPU PyTorch build and `False` for CUDA.
`predict_video.py` defaults to two PyTorch intra-op threads and one inter-op
thread; `inference/run_frames.py` defaults to PyTorch's intra-op setting
(`--threads 0`). No FPS cap is applied. Benchmark 1, 2, and 4 intra-op threads
on the target machine rather than assuming that hyperthreading makes four
threads faster.
For an explicit OpenMP/MKL environment trial, set these before launching
Python, and use the same value for `--threads`:

```powershell
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
```

CPU affinity is not forced: pinning a worker to one of the two physical cores
or its hyperthread can reduce throughput, so the OS scheduler is left free.

### CPU setup on Linux

Install Python 3.10 and its `venv` package first (for example,
`python3.10-venv` on Ubuntu), then run:

```bash
bash scripts/setup_cpu_linux.sh
.venv-cpu/bin/python -m pip check
.venv-cpu/bin/python -c "import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__, torch.cuda.is_available())"
```

### NVIDIA CUDA setup

On Ubuntu with Python 3.10 and an NVIDIA RTX 5060, first verify the driver:

```bash
nvidia-smi
python3.10 --version
sudo apt update
sudo apt install -y python3.10 python3.10-venv ffmpeg
```

Create a CUDA environment and install a PyTorch build that supports the
installed driver. CUDA 12.8 is the recommended starting point for RTX 5060
class Blackwell GPUs; verify the selected wheel on the target machine rather
than assuming its CUDA runtime equals the driver's toolkit package:

```bash
bash scripts/setup_gpu_linux.sh cu128
.venv-gpu/bin/python -m pip check
.venv-gpu/bin/python -c "import torch, torchvision, cv2; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'opencv', cv2.__version__); print('CUDA available:', torch.cuda.is_available(), 'PyTorch CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

Install a current NVIDIA driver, then use the official
[PyTorch installation selector](https://pytorch.org/get-started/locally/) to
choose the CUDA-compatible PyTorch and torchvision command for your OS and
Python. Create a separate environment and install those wheels before the
shared project requirements:

```powershell
py -3.13 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install --upgrade pip
# Run the torch/torchvision command produced by the official PyTorch selector.
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv-gpu\Scripts\python.exe -m pip check
.\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA device')"
```

Do not install `requirements-cpu.txt` in this GPU environment. Use `--device
cuda` only after `torch.cuda.is_available()` reports `True`; `--device auto`
selects CUDA when it is available and CPU otherwise. An explicit CUDA request
fails clearly when CUDA cannot be used. The existing model architecture and
checkpoint format do not depend on the inference device.

## Checkpoint

Inference requires the official ShanghaiTech Part A checkpoint
`original_repo/weights/SHTechA.pth`. It is not included in Git. Obtain it from
the [official upstream location](https://raw.githubusercontent.com/TencentYoutuResearch/CrowdCounting-P2PNet/main/weights/SHTechA.pth)
only if your use complies with its license, and place it at that path. The
checkpoint guide documents the expected size, SHA-256, verification commands,
and how to select another compatible checkpoint:
[checkpoints/README.md](checkpoints/README.md).

The inference loaders use safe CPU checkpoint deserialization and strict
state-dictionary matching. Missing, corrupt, or incompatible weights are
reported as errors; inference never silently falls back to random weights.
Supply another checkpoint with `--checkpoint` to `predict_video.py` or
`--weight` to `inference/run_frames.py`.

## Image inference and count evaluation

Supply a local directory of images; each image is processed independently to
avoid loading the entire dataset into memory. For example:

```powershell
.\.venv-cpu\Scripts\python.exe .\inference\run_frames.py `
  --frames-dir "C:\data\crowd_images" `
  --weight .\original_repo\weights\SHTechA.pth `
  --device cpu `
  --threads 0
```

`--threads 0` preserves PyTorch's default intra-op setting. Pass a positive
value to select an explicit benchmarked setting.

The script writes predicted counts, inference time, and head-point coordinates
to `outputs/predictions/crowd_point_annotations_predictions.csv`, and annotated
images to `outputs/evaluation/annotated_predictions/`. The inference resize
defaults to a 1024-pixel maximum long edge; coordinates are mapped back to the
original image dimensions.

To evaluate predictions against the project's point-count manifest:

```powershell
.\.venv-cpu\Scripts\python.exe .\evaluation\evaluate_counts.py `
  --dataset-root .\dataset\crowd_counting `
  --predictions .\outputs\predictions\crowd_point_annotations_predictions.csv `
  --checkpoint .\original_repo\weights\SHTechA.pth `
  --pretrained-weights-used
```

Evaluation requires the relevant local dataset images, annotations, and
manifests. See [dataset/README.md](dataset/README.md) for directory layouts,
dataset restrictions, and preparation scripts.

## Fine-tuning on JHU-CROWD++

The separate upstream-compatible fine-tuning command loads the original
`SHTechA.pth` checkpoint strictly and writes all training artifacts under
`outputs/finetuning_jhu/`. It validates annotations before training and
requires the real JHU image/GT directories. See
[docs/jhu-crowd-finetuning.md](docs/jhu-crowd-finetuning.md) for the audit
findings, integrity policy, smoke test, training, resume, and test-evaluation
commands. The raw JHU data is academic/non-commercial and is not included in
Git.

## Prerecorded video inference

`predict_video.py` accepts common MP4, AVI, or MOV inputs when the installed
OpenCV backend can decode their codecs. Provide a local video path and choose
the inference device:

```powershell
.\.venv-cpu\Scripts\python.exe .\predict_video.py `
  --input "C:\data\park_video.mp4" `
  --checkpoint .\original_repo\weights\SHTechA.pth `
  --device cpu `
  --threads 2 `
  --interop-threads 1 `
  --opencv-threads 1 `
  --channels-last `
  --output .\outputs\park_video\park_crowd_count_output.mp4
```

This processes the complete video without an FPS cap. Use `--max-frames 2` only
for a short smoke test. Omit `--device` for automatic selection or use
`--device cuda` on a verified CUDA environment.
`--threshold` controls the foreground point-confidence threshold, and
`--max-long-edge` controls inference resolution while points are mapped back
to the source frame.
`--frame-skip N` runs inference once per N decoded frames while retaining every
source frame in the output video. Existing head tracks are motion-predicted
and drawn on skipped frames; predicted points are not counted as new
detections, and tracks expire after their configured missed-frame tolerance.
This can increase effective stream coverage, but it does not increase the
model's per-frame inference speed. `--channels-last` is an experimental CPU
option and should only be used if the benchmark shows a throughput gain and an
acceptable count difference.

The output MP4 retains source dimensions and frame rate. A sibling
`park_frame_counts.csv` records counts, preprocessing/inference/postprocessing
latency, rolling inference and end-to-end processing FPS, CPU utilization, and
resident memory. `park_video_summary.json` includes run-wide averages and peak
memory. The live RTSP overlay reports rolling metrics over the latest 30
inferred frames. Inference FPS measures model forwards per second; processing
FPS includes preprocessing, inference, postprocessing, overlays, and recording
writes, but excludes model initialization. Existing output paths are protected:
select a new output path or explicitly pass `--overwrite`.

### Repeatable end-to-end CPU profiling

The streaming profiler warms up the model, then measures each stage for 100
frames without buffering the video in memory. It writes per-frame CSV metrics,
a JSON summary, and an annotated MP4. Use the same input, checkpoint,
resolution, and thread settings when comparing runs:

```powershell
.\.venv-cpu\Scripts\python.exe .\scripts\profile_video.py `
  --input ".\dataset\video\One person.mp4" `
  --checkpoint .\outputs\finetuning_jhu\run02\checkpoints\best_mae.pth `
  --warmup 5 `
  --max-frames 100 `
  --max-long-edge 1024 `
  --threads 2 `
  --interop-threads 1 `
  --opencv-threads 1 `
  --channels-last
```

The report separates capture, preprocessing, model forward, model
postprocessing, tracking, drawing, writing, display, and total time. It records
the actual resized input dimensions, inference and display rates, detection
counts, process CPU/RAM, system RAM availability, and PyTorch/OpenCV thread
settings. `--max-long-edge 768` or `640` can be used for resolution trials;
compare counts and visual quality before adopting a smaller input. Add
`--no-video` to exclude output encoding, or `--display` to include GUI time.

## Custom camera zones and occupancy

The annotation tool works only with a local snapshot or a frame from a local
video; it does not connect to a camera or start inference. Save a snapshot from
the camera using your usual camera/NVR tools, then run:

```bash
.venv-py310/bin/python annotate_zones.py \
  --camera-id lobby-camera \
  --source /path/to/lobby-snapshot.jpg
```

For a local reference video, add `--frame-index 120` (zero-based). The window
supports these controls:

- `z`, `x`, `f`: draw a zone, exclusion region, or floor boundary. Click
  vertices in order; click the first marker or press Enter to close the shape.
  New zones are named `Zone N`, assigned a unique `zone_id`, and start with
  capacity 20. No coordinates or JSON need to be entered.
- Click inside a polygon to select it. Drag a vertex to edit the boundary;
  press `m` to toggle whole-polygon movement. Press `u` to undo a vertex,
  `c` to clear points while drawing, or `r` to redraw the current polygon or
  replace a selected zone. Outside drawing mode, `n`, `c`, `k`, and `t` rename,
  change capacity, change category, and set Low/Medium capacity thresholds.
- `g`: mark at least four known image locations for ground calibration; press
  Enter and enter their corresponding ground-plane x/y coordinates. Use
  locations on one planar surface.
- `d` deletes the selected item, `p` previews the configuration and overlap
  warnings, `s` previews and confirms a save, and `q` exits without saving.

Completed polygons are shown with a translucent fill. The editor validates
vertex count, consecutive duplicates, self-intersections, zero area, and image
bounds. Saves are atomic and retain existing zones for that camera.

Each camera is stored as its own versioned JSON file under
`configs/cameras/`. These local files are git-ignored. Zone and mask vertices
are normalized to the reference frame; a resolution change with a compatible
aspect ratio reuses those coordinates. A changed aspect ratio or a substantial
change in the reference-frame signature prints a warning so alignment can be
reviewed. Annotation edits load the existing camera JSON before presenting the
editor.

Use the exact same `--camera-id` for prediction to select that configuration.
Without an explicit ID, video and RTSP sources get a stable source-derived ID;
prediction prints that ID so it can also be supplied to the annotation tool.
For local video:

```bash
.venv-py310/bin/python predict_video.py \
  --input /path/to/lobby-video.mp4 \
  --camera-id lobby-camera \
  --checkpoint original_repo/weights/SHTechA.pth \
  --device auto
```

For RTSP, pass that same ID in the existing explicit camera workflow:

```bash
.venv-py310/bin/python predict_video.py \
  --mode rtsp \
  --source-env P2PNET_RTSP_URL \
  --camera-id lobby-camera \
  --checkpoint original_repo/weights/SHTechA.pth \
  --device auto
```

`--zone-config-dir` selects another configuration directory.
`--hide-zone-overlay` hides zone graphics without disabling occupancy
calculation. Predictions are assigned to at most one zone: zones are checked
in saved JSON order and the first match wins. Overlapping polygons are
highlighted in the preview and warned about on save. Predictions in exclusions
or outside a configured floor boundary are discarded. Unassigned predictions
outside every zone do not contribute to any zone or total.

At the end of each four-second interval, the median is computed separately for
each zone; total occupancy is the sum of those published zone medians. The
published set stays visible until a later interval has valid samples. Empty or
interrupted intervals do not replace the last published counts; a final
non-empty partial interval is included in the run summary. CSV output contains
per-inference estimates and the most recently published zone set; JSON
summaries include each publication with its update time and sample count.
Zone geometry is prevalidated once per camera, and per-frame zone counts are
submitted through a thread-safe non-blocking queue to a separate aggregation
worker. The worker's median calculation and four-second publication never run
in the model inference path. Live summaries separately report model-forward
FPS, sustained inference throughput, display FPS, and capture-to-inference
end-to-end latency; prerecorded-video summaries report model-forward FPS,
sustained throughput, and per-frame processing latency (there is no live
display in that mode).
Each zone's occupancy percentage is count/capacity; the Low/Medium/High bands
use that zone's configurable capacity fractions, initially 50% and 80%.
Head-point markers are small red circles with thin dark/white outlines; their
radius scales with frame width from a 1920-pixel reference and is configurable
with `--marker-radius` (1-10, default 2). The marker option affects rendering
only, not predicted point coordinates, confidence filtering, or counts.

The config contains the camera identifier, reference dimensions and framing
signature, normalized custom polygons, capacities, categories, occupancy
thresholds, exclusion regions, optional floor boundary, and optional paired
image/ground calibration references (with a derived homography). Example
schema:

```json
{
  "version": 1,
  "camera_id": "lobby-camera",
  "reference_frame": {"width": 1920, "height": 1080},
  "zones": [
    {
      "name": "User-drawn area",
      "polygon": [[0.10, 0.20], [0.55, 0.20], [0.55, 0.90], [0.10, 0.90]],
      "capacity": 24,
      "category": "public",
      "thresholds": {"low_max": 0.5, "medium_max": 0.8}
    }
  ],
  "exclusion_regions": [],
  "floor_boundary": null,
  "ground_calibration": null,
  "assignment": {
    "policy": "first_matching_zone_in_configuration_order",
    "point_reference": "p2pnet_head_point_approximation",
    "footpoint_estimator": null
  }
}
```

The polygon above is illustrative only; no example zone is loaded as a
default. The homography is valid only for a calibrated planar surface and
cannot separate floors. P2PNet's `pred_points` are point detections trained
against annotated head points: they are not boxes, person tracks, footpoints,
or floor labels. A homography maps the selected point reference; it does not
turn a head point into a ground-contact estimate. The assignment API accepts
an optional footpoint estimator callback that returns one image-space
ground-contact point per unique prediction. No such estimator is bundled, so
without an external estimator the head-point fallback is explicitly
approximate, even with a homography. This system must not be used as a
life-safety or access-control guarantee.

## Live RTSP inference

The camera or NVR must be reachable over the network, have RTSP enabled, and
provide an account with permission to view the stream. Obtain the URL and stream
path from the device configuration or vendor documentation. The installed
OpenCV wheel has its FFmpeg backend enabled and the system FFmpeg has H.264 and
HEVC decoders, but the camera's actual stream codec is not verified until a
camera stream is tested.

For safer credential handling, place the URL in an environment variable rather
than a committed file or command line. On the local Ubuntu desktop, enter it
without echoing it or putting it in shell history:

```bash
read -rsp 'RTSP/RTSPS URL: ' P2PNET_RTSP_URL
printf '\n'
export P2PNET_RTSP_URL
export OPENCV_FFMPEG_CAPTURE_OPTIONS='rtsp_transport;tcp|fflags;nobuffer|flags;low_delay'
```

If a username or password contains URL-reserved characters such as `@`, `:`,
`/`, `?`, `#`, or `%`, percent-encode those characters in the credential
component. Do not paste the URL into logs or command-line arguments.

Confirm this is a local graphical desktop session before starting. The current
OpenCV wheel uses Qt's XCB plugin; it needs the desktop's `DISPLAY` (normally
provided by X11 or XWayland):

```bash
printf 'DISPLAY=%s  WAYLAND_DISPLAY=%s  SESSION=%s\n' \
  "${DISPLAY:-unset}" "${WAYLAND_DISPLAY:-unset}" "${XDG_SESSION_TYPE:-unset}"
.venv-py310/bin/python -c 'import cv2; print("OpenCV", cv2.__version__, "GUI", cv2.currentUIFramework())'
```

Start the pretrained P2PNet RTSP workflow from that desktop terminal. The
application opens a visible window, overlays count/points/status and timing,
and stops cleanly when you press `q` in the window. `Ctrl+C` is also supported.

```bash
.venv-py310/bin/python -u predict_video.py \
  --mode rtsp \
  --source-env P2PNET_RTSP_URL \
  --checkpoint original_repo/weights/SHTechA.pth \
  --device cuda
```

For interactive monitoring of one configured zone at a time, use
`--interactive-zones`. At startup, choose terminal-only or live video with
terminal reports. Both choices reuse the same RTSP connection and P2PNet model
when switching zones; terminal reports are printed every five seconds by
default. Terminal-only mode does not open a video window, and neither mode
creates video/report files. The zone file must already exist for the camera
identifier selected by `--camera-id` (or the source-derived identifier if
omitted).

```bash
.venv-py310/bin/python -u predict_video.py \
  --mode rtsp \
  --source-env P2PNET_RTSP_URL \
  --camera-id "Camera 1" \
  --zone-config-dir configs/cameras \
  --checkpoint original_repo/weights/SHTechA.pth \
  --device cuda \
  --interactive-zones \
  --report-interval 5
```

Select monitoring mode, then a numbered zone in the terminal; `Q` exits, and
`Ctrl+C` during monitoring returns to zone selection without reconnecting.
Use `--report-interval <seconds>` to change the reporting cadence.

For multi-camera monitoring, `run_monitor.py` reads `monitoring_zones` and
camera identifiers, names, and RTSP URL environment-variable references from
`configs/monitoring.yaml`. Add camera IDs to a group's `camera_ids` list to
include them; a camera can be in multiple groups. A selected group is distinct
from the individual camera-specific polygon zones. Each camera uses its own
saved polygon configuration, and a camera without one remains visible with an
unavailable count. The launcher loads the configured checkpoint once and
shares that model across independent latest-frame readers.
Override the YAML checkpoint with `--checkpoint`:

```bash
python3 run_monitor.py \
  --config configs/monitoring.yaml \
  --checkpoint outputs/finetuning_jhu/run02/checkpoints/best_mae.pth
```

The existing zone JSON format stores `camera_id` at the root and each
camera-specific zone's `name` and normalized `polygon` under `zones`.
Predictions are assigned to at most one polygon per camera using the existing
first-match policy. Each camera's displayed count sums its polygon counts;
the selected group's total sums those camera counts. It does not deduplicate
people observed by multiple cameras. `configs/cameras/` is git-ignored; create
camera polygons from a local snapshot or video with `annotate_zones.py`.
Missing or malformed polygon files are reported per camera without preventing
other feeds from running.

For optional annotated recording or a bounded 5-minute run:

```bash
.venv-py310/bin/python -u predict_video.py \
  --mode rtsp \
  --source-env P2PNET_RTSP_URL \
  --checkpoint original_repo/weights/SHTechA.pth \
  --device cuda --record --duration 300
```

The default RTSP outputs are:

- `outputs/rtsp/rtsp_crowd_count_output.mp4` when `--record` is enabled.
- `outputs/rtsp/rtsp_frame_counts.csv`.
- `outputs/rtsp/rtsp_video_summary.json`.

Recording preserves the incoming frame resolution; display resizing does not
change the saved video. The CSV separates preprocessing, inference,
postprocessing, and total processing time and records rolling inference/
processing FPS, CPU utilization, memory, count, timestamp, and camera status.
The live window reports display-update latency separately, and the summary
includes the decoded frame dimensions, reported stream FPS, and any terminal
connection/decode failure.
The JSON summary includes processed frames, count statistics, timing averages,
CPU/memory, total monitoring duration, and reconnect attempts. It does not
contain the source URL. Existing results are preserved; when default results
already exist, a timestamped set of output names is selected automatically.

The reader uses OpenCV's FFmpeg backend, bounded open/read timeouts, TCP
transport, a one-frame capture buffer where available, and a latest-frame
strategy. It validates decoded frames and retries temporary failures up to
`--max-reconnect-attempts`; exhaustion preserves partial results and exits with
a clear error. Reconnection waits are bounded and the reader thread is joined
on quit/interrupt.
Useful options:

| Option | Default | Description |
|---|---:|---|
| `--duration` | `0` | Monitoring duration in seconds; zero means until stopped |
| `--frame-skip` | `1` | Process every Nth received frame |
| `--max-long-edge` | `1024` | Maximum inference image edge, not recording size |
| `--threads` | `0` | PyTorch intra-op threads; zero preserves PyTorch's default |
| `--channels-last` | off | Experimental CPU memory format; benchmark first |
| `--reconnect-interval` | `3` | Delay between connection attempts, seconds |
| `--max-reconnect-attempts` | `10` | Finite reconnect limit |
| `--open-timeout-ms` / `--read-timeout-ms` | `5000` / `3000` | FFmpeg connection/read timeouts |
| `--recording-fps` | `15` | Fallback when stream FPS is unavailable |
| `--display-width` / `--display-height` | automatic | Initial display bounds; set both |

The live window fits the full camera frame into its viewport with preserved
aspect ratio and letterboxing. Head points are mapped from source-frame
coordinates to display coordinates; display resizing does not affect counts.
Recording and display dimensions are independent.

Configuration examples are in `configs/`. Use `--config
configs/rtsp.example.json` for non-secret settings; config paths are relative
to the project root and explicit command-line values take precedence. RTSP
URLs are rejected in JSON config files. Direct `--source "rtsp://..."` is
supported but may expose credentials in shell history or process listings.

### RTSP troubleshooting

- Verify the URL scheme, device address, port, stream path, account
  permissions, RTSP setting, firewall, and VPN.
- Ensure OpenCV reports FFmpeg support. If FFmpeg is unavailable or cannot
  decode the codec, install a compatible OpenCV build or use a camera stream
  codec supported by that FFmpeg build. Check decoders with
  `ffmpeg -hide_banner -decoders | grep -E 'h264|hevc'`.
- If `DISPLAY` is unset, run from a terminal opened in the local Ubuntu desktop
  session. The program fails early with a message instead of attempting an
  unusable Qt window. Do not set a guessed display value or use X11 forwarding.
- If Qt reports an XCB error, inspect the bundled plugin dependencies:
  `ldd .venv-py310/lib/python3.10/site-packages/cv2/qt/plugins/platforms/libqxcb.so | grep 'not found'`.
- Check GPU availability with `.venv-py310/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA")'`
  and monitor utilization in another terminal with `watch -n1 nvidia-smi`.
- For network reachability, test the camera host and RTSP port without placing
  credentials in command arguments, for example `nc -vz <camera-host> 554`.
- Check that the output folder is writable and the OpenCV build can write
  `mp4v` MP4 files if recording fails.
- Use `--no-display` on a headless computer; set `--duration` or stop with
  `Ctrl+C`.
- Do not paste credential-bearing RTSP URLs into issue reports or logs.

## Dataset setup and training

Datasets are not downloaded or bundled automatically. Follow
[dataset/README.md](dataset/README.md) for the expected P2PNet list/annotation
format and the JHU-CROWD++ license and layout. The raw JHU dataset, local
images/videos, and point annotations are excluded from Git.

The upstream `original_repo/train.py` is CUDA-oriented; CPU training and a
complete training workflow are not verified or claimed by this publication
prep. Training requires a prepared dataset and compatible CUDA PyTorch
installation. When the upstream training path requests pretrained VGG
initialization, it fetches hash-checked weights from the official PyTorch model
host. The inference architecture itself is unchanged. Do not treat the small
local sample or an unreviewed dataset as evidence of generalization.

## Tests and verification

Run the focused automated suite from the project root:

```powershell
.\.venv-cpu\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover device selection behavior, checkpoint-independent point
filtering, URL/config validation, simulated latest-frame and reconnect
behavior, output-name collision handling, and display aspect-ratio/point
mapping. They also verify preprocessing parity, rolling metrics, and local
process CPU/memory reporting. Zone tests cover polygon and boundary validation,
overlaps/exclusions, normalized resolution mapping, camera config isolation
and loading, framing/calibration validation, ground-contact estimator
integration, single-zone assignment, and four-second median consistency.
They do not prove access to a real camera or CUDA availability.

## Reproducible CPU benchmark

The benchmark decodes or loads a fixed set of frames once, then reuses those
same frames and the same strict-loaded checkpoint for every configuration. It
warms up each PyTorch configuration, compares the original preprocessing with
the allocation-reduced preprocessing, sweeps thread counts, and tests
channels-last layout. The report separates inference latency/FPS from
frame-to-count processing latency/FPS, and includes CPU utilization, memory,
per-frame count differences, and optional MAE/RMSE against ground truth.
Results are saved as JSON and CSV under the selected output directory.

On the i3-1115G4 target (four logical processors), run:

```powershell
.\.venv-cpu\Scripts\python.exe .\scripts\benchmark_cpu.py `
  --input .\dataset\video\park_video.mp4 `
  --checkpoint .\original_repo\weights\SHTechA.pth `
  --threads 1,2,4 `
  --warmup 3 `
  --max-frames 60 `
  --output-dir .\outputs\cpu_benchmark
```

For image folders, `--frames-dir` can replace `--input`. Adjacent same-stem
`.txt` point annotations are counted automatically. Otherwise provide a CSV
with `frame_id,count` columns (video frame IDs are one-based; image frame IDs
are paths relative to `--frames-dir`) using
`--ground-truth-csv .\ground_truth_counts.csv`. Without annotations, MAE/RMSE
are unavailable;
count differences are still compared against the original PyTorch output.

ONNX Runtime CPU and OpenVINO CPU are attempted only when their dependencies
are installed; unavailable or incompatible exports are recorded as such.
Optional installs are `python -m pip install onnx onnxruntime` or
`python -m pip install openvino`. Dynamic INT8 quantization is reported as not
applicable when the model has no dynamically quantizable linear layers (the
current P2PNet inference graph is convolution-based). The script does not
silently quantize the model or alter its resolution/checkpoint.

Choose the fastest measured configuration whose maximum count difference
matches your accuracy requirement, then pass its thread count to
`predict_video.py`. Results depend on the exact CPU, PyTorch build, OpenCV
backend, input resolution, and power/thermal state. Do not copy FPS numbers
from a different system as target-hardware results.

For a one/two-frame end-to-end video smoke test, use a local test video and
checkpoint:

```powershell
.\.venv-cpu\Scripts\python.exe .\predict_video.py `
  --input "C:\data\sample.mp4" `
  --checkpoint .\original_repo\weights\SHTechA.pth `
  --device cpu `
  --max-frames 2 `
  --output .\outputs\smoke\smoke.mp4
```

Do not claim CUDA or physical RTSP validation unless those environments have
actually been tested.

## References and publication

- X. Tian et al., “Rethinking Counting and Localization in Crowds: A Purely
  Point-Based Framework,” ICCV 2021,
  [paper](https://arxiv.org/abs/2107.12746).
- [Official Tencent P2PNet repository](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet)
  and its included [`original_repo/LICENSE`](original_repo/LICENSE).
- JHU-CROWD++ data is subject to the license provided by its authors; see the
  local `dataset/JHU-CROWD++/License` when the dataset is obtained.

There is deliberately no root `LICENSE`: the project combines upstream
research-restricted code, separately restricted datasets, and project
additions without a single established license. Review
[docs/LICENSING_AND_PUBLISHING.md](docs/LICENSING_AND_PUBLISHING.md) and the
staged file list before publishing. No repository was initialized and no
remote was pushed as part of this preparation.
