# Configuration examples

`video.example.json` and `rtsp.example.json` are consumed by the root
`predict_video.py` command using `--config`. Paths in these JSON files are
relative to the project root. Command-line options override JSON values.

The RTSP example specifies an environment-variable name, not a camera URL.
Set `P2PNET_RTSP_URL` using your local environment settings; the parser rejects
credential-bearing `source` values in JSON config files.

Image inference (`inference/run_frames.py`) and the upstream training script
currently use command-line options rather than these JSON files.

## YAML multi-camera monitoring

`monitoring.yaml` configures the checkpoint, inference device and options,
report interval, zone-config directory, available monitoring modes, camera
credentials by environment-variable reference, and monitoring groups. A
monitoring group selects cameras; it is separate from the polygon zones in
each camera's JSON file. For example:

```yaml
monitoring_zones:
  - id: "Zone 2"
    name: "Reception and Corridors"
    camera_ids:
      - "Camera 1"
      - "Camera 2"
      - "Camera 3"
      - "Camera 4"
```

Add a camera to a group by adding its exact `camera_id` to `camera_ids`. A
camera can belong to more than one group. Every referenced ID must exist in the
`cameras` list. When a group is selected, all enabled member cameras are shown
simultaneously in one responsive dashboard; four cameras use a 2×2 grid.
Only enabled cameras are connected.

Start it from the project root with:

```bash
python run_monitor.py
```

Or select another YAML file with `python run_monitor.py --config path/to/file.yaml`.
Checkpoint and zone-config paths are relative to the project root unless
absolute. The selected checkpoint must already exist; the launcher never
substitutes another checkpoint. Pass `--checkpoint <path>` to override the
checkpoint value in the YAML file; the resolved path is printed before model
loading.

Camera URLs should be supplied through environment variables referenced in
YAML, such as `${CAMERA_1_RTSP_URL}`. Set them in the shell without placing
credentials in command history. The example uses four environment-variable
placeholders; configure the ones for enabled cameras:

```bash
read -r -s -p "Camera 1 RTSP URL: " CAMERA_1_RTSP_URL; printf '\n'; export CAMERA_1_RTSP_URL
read -r -s -p "Camera 2 RTSP URL: " CAMERA_2_RTSP_URL; printf '\n'; export CAMERA_2_RTSP_URL
read -r -s -p "Camera 3 RTSP URL: " CAMERA_3_RTSP_URL; printf '\n'; export CAMERA_3_RTSP_URL
read -r -s -p "Camera 4 RTSP URL: " CAMERA_4_RTSP_URL; printf '\n'; export CAMERA_4_RTSP_URL
```

Enter credentials with URL-encoded special characters (for example `%40` for
`@`). The local `.env` pattern is ignored by Git, but the launcher does not
automatically read `.env` files; export the variables in the launching shell.
Only enabled cameras are passed to the RTSP readers.

Camera zone polygons remain in the existing per-camera JSON format under
`configs/cameras` (or the configured `zone_config_dir`). Use
`annotate_zones.py` with the same `camera_id` values to create or update them.
The version 1 format stores `camera_id` at the document root and zone
`name`/normalized `polygon` values in the `zones` list. Newly drawn zones also
store a unique `zone_id`; this field is optional when loading older version 1
files, so existing camera configs remain compatible. Capacity, category,
thresholds, exclusion regions, frame signature, and optional calibration stay
camera-specific. A monitoring group does not need to match polygon names
between cameras: each camera uses its own saved polygon configuration. Its
displayed count is the sum of predictions assigned to that camera's configured
polygons (each prediction is assigned to at most one polygon by the existing
first-match policy). The zone total is the sum of camera counts; people seen by
multiple cameras are **not deduplicated** across cameras.

The launcher prints each configured camera's exact zone JSON path and saved
zone names. If a camera has no polygon file, the dashboard still shows its
stream but reports its count as unavailable. Malformed camera configuration
files produce a clear warning for that camera without preventing other feeds
from running. Use `annotate_zones.py` with the exact camera ID to create
camera-specific polygons from local reference footage.
