"""Load monitoring YAML and launch the existing multi-camera RTSP monitor.

Advanced options remain available while sharing one configured P2PNet model.
"""

import argparse
import math
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import yaml


MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = MODEL_ROOT / "configs" / "monitoring.yaml"
ENVIRONMENT_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

sys.path.insert(0, str(MODEL_ROOT / "original_repo"))

from inference.device import resolve_device
from inference.zones import (
    camera_config_path,
    find_camera_config_path,
    load_camera_config,
)
import predict_video


def _require_mapping(value, section, required_keys, optional_keys=()):
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{section}' must be a mapping.")
    missing = set(required_keys) - set(value)
    unknown = set(value) - set(required_keys) - set(optional_keys)
    if missing:
        raise ValueError(
            f"Configuration section '{section}' is missing required keys: "
            + ", ".join(sorted(missing))
        )
    if unknown:
        raise ValueError(
            f"Configuration section '{section}' has unknown keys: "
            + ", ".join(sorted(unknown))
        )


def _resolve_environment(value, environment, camera_id):
    missing = []

    def replace(match):
        variable = match.group(1)
        resolved = environment.get(variable)
        if not resolved:
            missing.append(variable)
            return match.group(0)
        return resolved

    resolved = ENVIRONMENT_VARIABLE.sub(replace, value)
    if missing:
        raise ValueError(
            f"Camera '{camera_id}' is missing required environment variable(s): "
            + ", ".join(sorted(set(missing)))
        )
    if "$" in resolved:
        raise ValueError(
            f"Camera '{camera_id}' has an invalid environment variable "
            "placeholder in rtsp_url; use the ${VARIABLE_NAME} format."
        )
    return resolved


def _validate_rtsp_url(url, camera_id):
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as error:
        raise ValueError(
            f"Camera '{camera_id}' has an invalid RTSP URL or port."
        ) from error
    if (
        parsed.scheme.lower() not in {"rtsp", "rtsps"}
        or not parsed.hostname
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError(
            f"Camera '{camera_id}' must have a valid rtsp:// or rtsps:// URL."
        )

    return url


def load_monitoring_config(
    config_path=DEFAULT_CONFIG,
    environ=None,
    checkpoint_override=None,
    resolve_camera_urls=True,
    validate_mode_inputs=True,
):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = MODEL_ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Monitoring configuration file does not exist: {config_path}"
        )

    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = f" at line {mark.line + 1}" if mark is not None else ""
        raise ValueError(f"Could not parse monitoring YAML{location}.") from None
    if not isinstance(config, dict):
        raise ValueError("Monitoring configuration must contain a YAML mapping.")

    _require_mapping(
        config,
        "root",
        {"model", "monitoring", "inference", "cameras", "monitoring_zones"},
        {"mode", "video", "output_dir"},
    )
    mode = config.get("mode", "live")
    if not isinstance(mode, str) or mode not in {"video", "live"}:
        raise ValueError("mode must be either 'video' or 'live'.")
    model = config["model"]
    _require_mapping(model, "model", {"checkpoint", "device"})
    monitoring = config["monitoring"]
    _require_mapping(
        monitoring,
        "monitoring",
        {
            "report_interval",
            "interactive_zones",
            "zone_config_dir",
            "terminal_only",
            "live_video",
        },
        {"selected_zone", "display"},
    )
    inference = config["inference"]
    _require_mapping(
        inference,
        "inference",
        {"threshold", "frame_skip"},
        {
            "max_long_edge",
            "cpu_threads",
            "cpu_interop_threads",
            "opencv_threads",
            "channels_last",
        },
    )

    checkpoint_value = (
        checkpoint_override
        if checkpoint_override is not None
        else model["checkpoint"]
    )
    if not isinstance(checkpoint_value, (str, Path)) or not str(
        checkpoint_value
    ).strip():
        raise ValueError("The selected checkpoint must be a non-empty path string.")
    checkpoint_path = Path(checkpoint_value)
    if not checkpoint_path.is_absolute():
        checkpoint_path = MODEL_ROOT / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Selected P2PNet checkpoint does not exist: {checkpoint_path}"
        )

    if not isinstance(model["device"], str) or not model["device"].strip():
        raise ValueError("model.device must be a non-empty device string.")
    if model["device"] not in {"auto", "cpu", "cuda"} and not re.fullmatch(
        r"cuda:\d+",
        model["device"],
    ):
        raise ValueError("model.device must be auto, cpu, cuda, or cuda:<index>.")
    try:
        device = resolve_device(model["device"])
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid inference device '{model['device']}': {error}") from error

    report_interval = monitoring["report_interval"]
    if (
        isinstance(report_interval, bool)
        or not isinstance(report_interval, (int, float))
        or not math.isfinite(report_interval)
        or report_interval <= 0
    ):
        raise ValueError("monitoring.report_interval must be a positive number.")
    if type(monitoring["interactive_zones"]) is not bool:
        raise ValueError("monitoring.interactive_zones must be true or false.")
    if not monitoring["interactive_zones"]:
        raise ValueError(
            "monitoring.interactive_zones must be true for the zone monitor."
        )
    for key in ("terminal_only", "live_video"):
        if type(monitoring[key]) is not bool:
            raise ValueError(f"monitoring.{key} must be true or false.")
    if not monitoring["terminal_only"] and not monitoring["live_video"]:
        raise ValueError(
            "At least one monitoring mode must be enabled: terminal_only or live_video."
        )
    if not isinstance(monitoring["zone_config_dir"], str) or not monitoring[
        "zone_config_dir"
    ].strip():
        raise ValueError("monitoring.zone_config_dir must be a non-empty path string.")
    zone_config_dir = Path(monitoring["zone_config_dir"])
    if not zone_config_dir.is_absolute():
        zone_config_dir = MODEL_ROOT / zone_config_dir

    output_dir_value = config.get("output_dir", "outputs")
    if not isinstance(output_dir_value, str) or not output_dir_value.strip():
        raise ValueError("output_dir must be a non-empty path string.")
    output_dir = Path(output_dir_value)
    if not output_dir.is_absolute():
        output_dir = MODEL_ROOT / output_dir
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output directory is not a directory: {output_dir}")
    selected_zone = monitoring.get("selected_zone")
    if selected_zone is not None and (
        not isinstance(selected_zone, str) or not selected_zone.strip()
    ):
        raise ValueError("monitoring.selected_zone must be a non-empty zone ID or name.")
    display = monitoring.get("display")
    if display is not None and type(display) is not bool:
        raise ValueError("monitoring.display must be true or false.")

    threshold = inference["threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("inference.threshold must be between 0 and 1.")
    frame_skip = inference["frame_skip"]
    if type(frame_skip) is not int or frame_skip < 1:
        raise ValueError("inference.frame_skip must be a positive integer.")
    max_long_edge = inference.get("max_long_edge", 1024)
    if type(max_long_edge) is not int or max_long_edge < 128:
        raise ValueError("inference.max_long_edge must be an integer of at least 128.")
    cpu_threads = inference.get("cpu_threads", 2)
    cpu_interop_threads = inference.get("cpu_interop_threads", 1)
    opencv_threads = inference.get("opencv_threads", 1)
    logical_processors = max(1, os.cpu_count() or 1)
    for key, value in (
        ("cpu_threads", cpu_threads),
        ("cpu_interop_threads", cpu_interop_threads),
    ):
        if type(value) is not int or not 1 <= value <= logical_processors:
            raise ValueError(
                f"inference.{key} must be between 1 and the logical processor count."
            )
    if (
        type(opencv_threads) is not int
        or not 0 <= opencv_threads <= logical_processors
    ):
        raise ValueError(
            "inference.opencv_threads must be between 0 and the logical processor count."
        )
    channels_last = inference.get("channels_last", False)
    if type(channels_last) is not bool:
        raise ValueError("inference.channels_last must be true or false.")

    cameras = config["cameras"]
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("cameras must be a non-empty list.")
    environment = os.environ if environ is None else environ
    resolved_cameras = []
    camera_ids = set()
    for index, camera in enumerate(cameras, start=1):
        _require_mapping(
            camera,
            f"cameras[{index}]",
            {"camera_id", "name", "rtsp_url", "enabled"},
        )
        camera_id = camera["camera_id"]
        name = camera["name"]
        if (
            not isinstance(camera_id, str)
            or not camera_id.strip()
            or camera_id != camera_id.strip()
        ):
            raise ValueError(f"cameras[{index}].camera_id must be a non-empty string.")
        if camera_id in camera_ids:
            raise ValueError(f"Camera identifier '{camera_id}' is duplicated.")
        camera_ids.add(camera_id)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Camera '{camera_id}' name must be a non-empty string.")
        if type(camera["enabled"]) is not bool:
            raise ValueError(f"Camera '{camera_id}' enabled must be true or false.")
        raw_url = camera["rtsp_url"]
        if not isinstance(raw_url, str):
            raise ValueError(f"Camera '{camera_id}' rtsp_url must be a string.")
        if raw_url.strip() and not ENVIRONMENT_VARIABLE.fullmatch(raw_url.strip()):
            raise ValueError(
                f"Camera '{camera_id}' rtsp_url must be a single "
                "${VARIABLE_NAME} placeholder; keep camera URLs and credentials "
                "out of monitoring.yaml."
            )
        if camera["enabled"] and mode == "live" and resolve_camera_urls:
            if not raw_url.strip():
                raise ValueError(
                    f"Enabled camera '{camera_id}' requires an RTSP URL."
                )
            resolved_url = _resolve_environment(raw_url, environment, camera_id)
            resolved_url = _validate_rtsp_url(resolved_url, camera_id)
            resolved_cameras.append({
                "camera_id": camera_id,
                "name": name,
                "rtsp_url": resolved_url,
                "enabled": True,
            })

        elif mode != "live" or not resolve_camera_urls:
            resolved_cameras.append({
                "camera_id": camera_id,
                "name": name,
                "enabled": camera["enabled"],
            })

    if mode == "live" and resolve_camera_urls and not resolved_cameras:
        raise ValueError("At least one camera must be enabled.")

    monitoring_zones = config["monitoring_zones"]
    if not isinstance(monitoring_zones, list) or not monitoring_zones:
        raise ValueError("monitoring_zones must be a non-empty list.")
    resolved_monitoring_zones = []
    zone_ids = set()
    zone_names = set()
    for index, zone in enumerate(monitoring_zones, start=1):
        _require_mapping(
            zone,
            f"monitoring_zones[{index}]",
            {"id", "name", "camera_ids"},
        )
        zone_id = zone["id"]
        zone_name = zone["name"]
        if (
            not isinstance(zone_id, str)
            or not zone_id.strip()
            or zone_id != zone_id.strip()
        ):
            raise ValueError(
                f"monitoring_zones[{index}].id must be a non-empty identifier."
            )
        if zone_id in zone_ids:
            raise ValueError(f"Monitoring zone identifier '{zone_id}' is duplicated.")
        if not isinstance(zone_name, str) or not zone_name.strip():
            raise ValueError(
                f"Monitoring zone '{zone_id}' name must be a non-empty string."
            )
        if zone_name in zone_names:
            raise ValueError(f"Monitoring zone name '{zone_name}' is duplicated.")
        zone_ids.add(zone_id)
        zone_names.add(zone_name)

        zone_camera_ids = zone["camera_ids"]
        if not isinstance(zone_camera_ids, list) or not zone_camera_ids:
            raise ValueError(
                f"Monitoring zone '{zone_id}' camera_ids must be a non-empty list."
            )
        seen_zone_camera_ids = set()
        for camera_id in zone_camera_ids:
            if not isinstance(camera_id, str) or not camera_id.strip():
                raise ValueError(
                    f"Monitoring zone '{zone_id}' has an invalid camera identifier."
                )
            if camera_id in seen_zone_camera_ids:
                raise ValueError(
                    f"Monitoring zone '{zone_id}' repeats camera '{camera_id}'."
                )
            if camera_id not in camera_ids:
                raise ValueError(
                    f"Monitoring zone '{zone_id}' references unknown camera "
                    f"'{camera_id}'."
                )
            seen_zone_camera_ids.add(camera_id)
        resolved_monitoring_zones.append({
            "id": zone_id,
            "name": zone_name,
            "camera_ids": list(zone_camera_ids),
        })

    if selected_zone is not None:
        selected = next(
            (
                zone
                for zone in resolved_monitoring_zones
                if selected_zone in (zone["id"], zone["name"])
            ),
            None,
        )
        if selected is None:
            raise ValueError(
                f"Monitoring zone '{selected_zone}' is not configured."
            )
        selected_zone = selected["id"]

    video_config = None
    if mode == "video" and validate_mode_inputs:
        video = config.get("video")
        _require_mapping(
            video,
            "video",
            {
                "input",
                "camera_id",
                "output",
                "csv_output",
                "display",
                "save_video",
                "save_csv",
            },
        )
        input_value = video["input"]
        if not isinstance(input_value, str) or not input_value.strip():
            raise ValueError("video.input must be a non-empty video path.")
        input_path = Path(input_value)
        if not input_path.is_absolute():
            input_path = MODEL_ROOT / input_path
        input_path = input_path.resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Input video does not exist: {input_path}")
        camera_id = video["camera_id"]
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("video.camera_id must be a non-empty camera identifier.")
        if camera_id not in camera_ids:
            raise ValueError(f"Invalid camera ID '{camera_id}' in video.camera_id.")
        for key in ("output", "csv_output"):
            value = video[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"video.{key} must be a non-empty output path.")
        video_output = Path(video["output"])
        csv_output = Path(video["csv_output"])
        if not video_output.is_absolute():
            video_output = MODEL_ROOT / video_output
        if not csv_output.is_absolute():
            csv_output = MODEL_ROOT / csv_output
        if video_output.suffix.lower() != ".mp4":
            raise ValueError("video.output must use the .mp4 extension.")
        for key in ("display", "save_video", "save_csv"):
            if type(video[key]) is not bool:
                raise ValueError(f"video.{key} must be true or false.")
        video_config = {
            "input": input_path,
            "camera_id": camera_id,
            "output": video_output.resolve(),
            "csv_output": csv_output.resolve(),
            "display": video["display"],
            "save_video": video["save_video"],
            "save_csv": video["save_csv"],
        }

    return {
        "mode": mode,
        "model": {"checkpoint": checkpoint_path, "device": device},
        "monitoring": {
            "report_interval": float(report_interval),
            "interactive_zones": monitoring["interactive_zones"],
            "zone_config_dir": zone_config_dir,
            "terminal_only": monitoring["terminal_only"],
            "live_video": monitoring["live_video"],
            "selected_zone": selected_zone,
            "display": display,
        },
        "inference": {
            "threshold": float(threshold),
            "frame_skip": frame_skip,
            "max_long_edge": max_long_edge,
            "cpu_threads": cpu_threads,
            "cpu_interop_threads": cpu_interop_threads,
            "opencv_threads": opencv_threads,
            "channels_last": channels_last,
        },
        "cameras": resolved_cameras,
        "monitoring_zones": resolved_monitoring_zones,
        "video": video_config,
        "output_dir": output_dir.resolve(),
    }


def load_camera_zone_configs(cameras, zone_config_dir, output_fn=print):
    loaded_cameras = []
    for camera in cameras:
        try:
            config_path = find_camera_config_path(
                zone_config_dir,
                camera["camera_id"],
            ) or camera_config_path(zone_config_dir, camera["camera_id"])
            zone_config = load_camera_config(zone_config_dir, camera["camera_id"])
        except ValueError as error:
            output_fn(
                f"  Could not load polygon configuration for camera "
                f"'{camera['camera_id']}': {error}"
            )
            camera = {**camera, "zone_config": None}
            loaded_cameras.append(camera)
            continue
        output_fn(
            f"Camera '{camera['name']}' ({camera['camera_id']}) zone file: "
            f"{config_path.resolve()}"
        )
        camera = {**camera, "zone_config": zone_config}
        loaded_cameras.append(camera)
        if zone_config is None:
            output_fn(
                "  No saved zone configuration. Annotate this camera with "
                "`python annotate_zones.py --camera-id <CAMERA_ID> --source "
                "<LOCAL_IMAGE_OR_VIDEO> --config-dir <ZONE_CONFIG_DIR>`."
            )
        elif not zone_config["zones"]:
            output_fn(
                "  Configuration contains no zones. Add polygons with "
                "`annotate_zones.py` before monitoring."
            )
        else:
            output_fn(
                "  Configured zones: "
                + ", ".join(zone["name"] for zone in zone_config["zones"])
            )

    return loaded_cameras


def build_parser():
    parser = argparse.ArgumentParser(
        description="Launch YAML-configured P2PNet RTSP zone monitoring."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Monitoring YAML file (default: configs/monitoring.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Override the checkpoint path in the YAML configuration.",
    )
    parser.add_argument("--zone", help="Select a monitoring zone ID or name.")
    display_group = parser.add_mutually_exclusive_group()
    display_group.add_argument(
        "--display",
        dest="display",
        action="store_true",
        help="Show the live multi-camera dashboard.",
    )
    display_group.add_argument(
        "--no-display",
        dest="display",
        action="store_false",
        help="Run live monitoring in the terminal only.",
    )
    parser.set_defaults(display=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config_path = args.config
    if not config_path.is_absolute():
        config_path = MODEL_ROOT / config_path
    print(f"Monitoring configuration file: {config_path.resolve()}")
    config = load_monitoring_config(
        config_path,
        checkpoint_override=args.checkpoint,
    )
    if config["mode"] != "live":
        raise ValueError("run_monitor.py only launches live mode; use python run.py.")
    selected_zone = args.zone or config["monitoring"]["selected_zone"]
    if selected_zone is not None:
        selected = next(
            (
                zone
                for zone in config["monitoring_zones"]
                if selected_zone in (zone["id"], zone["name"])
            ),
            None,
        )
        if selected is None:
            raise ValueError(f"Monitoring zone '{selected_zone}' is not configured.")
        selected_zone = selected["id"]
    display = args.display
    if display is None:
        display = config["monitoring"]["display"]
    cameras = load_camera_zone_configs(
        config["cameras"],
        config["monitoring"]["zone_config_dir"],
    )

    postprocessor_args = predict_video.parse_args([])
    postprocessor_args.threshold = config["inference"]["threshold"]
    postprocessor_args.frame_skip = config["inference"]["frame_skip"]
    postprocessor_args.max_long_edge = config["inference"]["max_long_edge"]
    postprocessor_args.threads = config["inference"]["cpu_threads"]
    postprocessor_args.interop_threads = config["inference"][
        "cpu_interop_threads"
    ]
    postprocessor_args.opencv_threads = config["inference"]["opencv_threads"]
    postprocessor = predict_video.build_postprocessor(postprocessor_args)

    if config["model"]["device"].type == "cpu":
        predict_video.torch.set_num_threads(postprocessor_args.threads)
        predict_video.torch.set_num_interop_threads(
            postprocessor_args.interop_threads
        )
        if postprocessor_args.opencv_threads:
            predict_video.cv2.setNumThreads(postprocessor_args.opencv_threads)

    print(f"Using P2PNet checkpoint: {config['model']['checkpoint']}")
    model = predict_video.load_model(
        config["model"]["checkpoint"],
        config["model"]["device"],
    )
    if (
        config["model"]["device"].type == "cpu"
        and config["inference"]["channels_last"]
    ):
        model.to(memory_format=predict_video.torch.channels_last)
    print(f"Using inference device: {config['model']['device']}")
    monitor_args = argparse.Namespace(
        report_interval=config["monitoring"]["report_interval"],
        frame_skip=postprocessor_args.frame_skip,
        threshold=config["inference"]["threshold"],
        max_long_edge=postprocessor_args.max_long_edge,
        marker_radius=2,
        reconnect_interval=3.0,
        max_reconnect_attempts=10,
        open_timeout_ms=5000,
        read_timeout_ms=3000,
        terminal_only=config["monitoring"]["terminal_only"],
        live_video=config["monitoring"]["live_video"],
        show_video=display,
        fixed_show_video=display,
        selected_zone=selected_zone,
    )
    monitor_args.postprocessor = postprocessor
    try:
        predict_video.run_interactive_cameras(
            monitor_args,
            model,
            cameras,
            monitoring_zones=config["monitoring_zones"],
        )
    finally:
        del model
        if config["model"]["device"].type == "cuda":
            predict_video.torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
