# Configuration examples

`video.example.json` and `rtsp.example.json` are consumed by the root
`predict_video.py` command using `--config`. Paths in these JSON files are
relative to the project root. Command-line options override JSON values.

The RTSP example specifies an environment-variable name, not a camera URL.
Set `P2PNET_RTSP_URL` using your local environment settings; the parser rejects
credential-bearing `source` values in JSON config files.

Image inference (`inference/run_frames.py`) and the upstream training script
currently use command-line options rather than these JSON files.

## YAML RTSP zone monitoring

`monitoring.yaml` configures the checkpoint, inference device and options,
report interval, zone-config directory, available monitoring modes, and
multiple cameras. Start it from the project root with:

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
credentials in command history:

```bash
read -r -s -p "Camera 1 RTSP URL: " CAMERA_1_RTSP_URL; printf '\n'; export CAMERA_1_RTSP_URL
read -r -s -p "Camera 2 RTSP URL: " CAMERA_2_RTSP_URL; printf '\n'; export CAMERA_2_RTSP_URL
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
camera-specific. A zone's exact, case-sensitive `name` remains its logical key
across camera files; `zone_id` identifies a zone within its camera config.
Thus, cameras can use different polygons for one matching zone name. Selecting
that logical zone opens each camera's independent RTSP reader and counts only
its own frames against its own polygon.

The launcher prints each configured camera's exact zone JSON path and saved
zone names. If files are missing, it does not create empty configurations;
it reports the expected paths and the `annotate_zones.py` command needed to
create the annotations from local reference footage.
