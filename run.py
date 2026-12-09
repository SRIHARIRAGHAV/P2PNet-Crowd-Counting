"""Launch the configured recorded-video or multi-camera live workflow.

The YAML-backed entry point delegates inference to the existing project APIs.
"""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "original_repo"))

import predict_video
import run_monitor
from inference.zones import find_camera_config_path, load_camera_config


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "monitoring.yaml"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Launch the P2PNet video or live workflow from YAML."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML configuration (default: configs/monitoring.yaml).",
    )
    return parser


def _validate_zone_config(camera_id, zone_config_dir):
    config_path = find_camera_config_path(zone_config_dir, camera_id)
    if config_path is None:
        raise FileNotFoundError(
            f"Missing zone configuration for camera '{camera_id}' in "
            f"'{zone_config_dir}'."
        )
    zone_config = load_camera_config(zone_config_dir, camera_id)
    if zone_config is None or not zone_config.get("zones"):
        raise ValueError(
            f"Camera '{camera_id}' has no configured polygon zones in "
            f"'{config_path}'."
        )


def _ensure_output_directories(config):
    output_dirs = [config["output_dir"]]
    if config["mode"] == "video":
        video = config["video"]
        output_dirs.append(video["output"].parent)
        if video["save_csv"]:
            output_dirs.append(video["csv_output"].parent)
    for output_dir in dict.fromkeys(output_dirs):
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ValueError(
                f"Invalid output directory '{output_dir}': {error}"
            ) from error
        if not output_dir.is_dir():
            raise ValueError(f"Invalid output directory: {output_dir}")


def _run_video(config):
    video = config["video"]
    _validate_zone_config(video["camera_id"], config["monitoring"]["zone_config_dir"])

    argv = [
        "--input",
        str(video["input"]),
        "--checkpoint",
        str(config["model"]["checkpoint"]),
        "--device",
        str(config["model"]["device"]),
        "--camera-id",
        video["camera_id"],
        "--zone-config-dir",
        str(config["monitoring"]["zone_config_dir"]),
        "--threshold",
        str(config["inference"]["threshold"]),
        "--frame-skip",
        str(config["inference"]["frame_skip"]),
        "--max-long-edge",
        str(config["inference"]["max_long_edge"]),
        "--threads",
        str(config["inference"]["cpu_threads"]),
        "--interop-threads",
        str(config["inference"]["cpu_interop_threads"]),
        "--opencv-threads",
        str(config["inference"]["opencv_threads"]),
        "--report-interval",
        str(config["monitoring"]["report_interval"]),
        "--output",
        str(video["output"]),
        "--csv-output",
        str(video["csv_output"]),
        "--overwrite",
    ]
    if (
        config["model"]["device"].type == "cpu"
        and config["inference"]["channels_last"]
    ):
        argv.append("--channels-last")
    if not video["display"]:
        argv.append("--no-display")
    if not video["save_video"]:
        argv.append("--no-save-video")
    if not video["save_csv"]:
        argv.append("--no-save-csv")
    predict_video.main(argv)


def _run_live(config, config_path):
    monitoring = config["monitoring"]
    if monitoring["selected_zone"] is None:
        raise ValueError(
            "monitoring.selected_zone is required in live mode and must match "
            "a configured monitoring zone ID or name."
        )
    zone = next(
        zone
        for zone in config["monitoring_zones"]
        if zone["id"] == monitoring["selected_zone"]
    )
    cameras_by_id = {camera["camera_id"]: camera for camera in config["cameras"]}
    for camera_id in zone["camera_ids"]:
        camera = cameras_by_id.get(camera_id)
        if camera is None:
            raise ValueError(
                f"Monitoring zone '{zone['id']}' includes disabled camera "
                f"'{camera_id}'."
            )
        _validate_zone_config(camera_id, monitoring["zone_config_dir"])

    argv = ["--config", str(config_path)]
    argv.extend(["--zone", zone["id"]])
    argv.append("--display" if monitoring["display"] is not False else "--no-display")
    run_monitor.main(argv)


def main(argv=None):
    args = build_parser().parse_args(argv)
    config_path = args.config
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = run_monitor.load_monitoring_config(config_path)
    _ensure_output_directories(config)
    if config["mode"] == "video":
        _run_video(config)
    else:
        _run_live(config, config_path)


if __name__ == "__main__":
    main()
