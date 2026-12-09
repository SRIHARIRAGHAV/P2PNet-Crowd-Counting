"""Interactive smoke-test runner for recorded, RTSP, and USB-camera inference."""

from datetime import datetime
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
import yaml

import predict_video


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "inference_test.yaml"
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "finetuning_jhu"
    / "run02"
    / "checkpoints"
    / "best_mae.pth"
)


def load_config(config_path=CONFIG_PATH):
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    except OSError as error:
        raise FileNotFoundError(
            f"Could not read inference test configuration: {config_path}"
        ) from error
    except yaml.YAMLError as error:
        raise ValueError(
            f"Inference test configuration is not valid YAML: {config_path}"
        ) from error

    required_keys = {"recorded_videos", "rtsp_url"}
    if not isinstance(config, dict) or set(config) != required_keys:
        raise ValueError(
            "The YAML configuration must contain only 'recorded_videos' "
            "and 'rtsp_url'."
        )
    if (
        not isinstance(config["recorded_videos"], list)
        or not config["recorded_videos"]
        or not all(
            isinstance(path, str) and path.strip()
            for path in config["recorded_videos"]
        )
    ):
        raise ValueError("'recorded_videos' must be a non-empty list of paths.")
    if not isinstance(config["rtsp_url"], str):
        raise ValueError("'rtsp_url' must be a string.")
    return config


def prompt_selection(title, options):
    if not options:
        raise ValueError(f"No choices are available for {title.lower()}.")
    print(f"\n{title}")
    for number, label in enumerate(options, start=1):
        print(f"{number}. {label}")
    while True:
        try:
            selection = input("Select an option: ").strip()
        except EOFError:
            print("\nInput closed; exiting.")
            return None
        if selection.isdigit() and 1 <= int(selection) <= len(options):
            return int(selection)
        print(f"Enter a number from 1 to {len(options)}.")


def select_device(selection):
    if selection == 1:
        return predict_video.resolve_device("cpu")
    if selection == 2:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "GPU was selected, but CUDA is unavailable. Select CPU or "
                "install a CUDA-enabled PyTorch build with a compatible GPU."
            )
        return predict_video.resolve_device("cuda")
    raise ValueError("Device selection must be 1 (CPU) or 2 (GPU).")


def _show_frame(frame, window_created):
    try:
        if not window_created:
            cv2.namedWindow(predict_video.LIVE_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.imshow(predict_video.LIVE_WINDOW_NAME, frame)
        return True, (cv2.waitKey(1) & 0xFF) == ord("q")
    except cv2.error as error:
        raise RuntimeError(
            "Could not display the inference window. Check that OpenCV has a "
            "working desktop GUI backend."
        ) from error


def _run_recorded_video(video_path, model, args):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"OpenCV could not open video '{video_path}'. Check its format and codec."
        )

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise RuntimeError(f"Video has an invalid frame rate: {video_path}")

    frame_number = 0
    window_created = False
    update_timer = predict_video.CountUpdateTimer()
    last_count = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1
            points = []
            if update_timer.is_due():
                try:
                    points, _, _, _ = predict_video.prepare_and_infer(
                        frame,
                        model,
                        args.threshold,
                        args.max_long_edge,
                    )
                except (RuntimeError, ValueError, TypeError, IndexError, cv2.error) as error:
                    print(
                        f"Inference failed for recorded video "
                        f"({type(error).__name__}); keeping the last count."
                    )
                else:
                    last_count = len(points)
            status = (
                predict_video.status_for_count(
                    last_count,
                    args.low_max_count,
                    args.moderate_max_count,
                )
                if last_count is not None
                else "WAITING FOR COUNT"
            )
            predict_video.draw_overlay(
                frame,
                points,
                frame_number,
                predict_video.timestamp_for_frame(frame_number, fps),
                status,
                marker_radius=args.marker_radius,
                marker_points=points,
                display_count=last_count if last_count is not None else "--",
                next_update_in=update_timer.seconds_until_due(),
            )
            window_created, should_quit = _show_frame(frame, window_created)
            if should_quit:
                break
        if frame_number == 0:
            raise RuntimeError(f"No frames could be read from video: {video_path}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


def _run_live_frames(frame_source, model, args, camera_name, rtsp_reader=None):
    window_created = False
    frame_number = 0
    sequence = 0
    update_timer = predict_video.CountUpdateTimer()
    last_count = None
    last_inference_ms = 0.0
    last_processing_fps = 0.0
    try:
        while True:
            if rtsp_reader is not None:
                (
                    sequence,
                    frame,
                    _,
                    _,
                    reader_finished,
                    failure_reason,
                ) = rtsp_reader.get_latest(sequence, timeout=0.1)
                if frame is None:
                    if reader_finished:
                        raise RuntimeError(
                            failure_reason or "RTSP stream ended without a frame."
                        )
                    try:
                        if not window_created:
                            cv2.namedWindow(
                                predict_video.LIVE_WINDOW_NAME,
                                cv2.WINDOW_NORMAL,
                            )
                            window_created = True
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break
                    except cv2.error as error:
                        raise RuntimeError(
                            "Could not display the inference window. Check that "
                            "OpenCV has a working desktop GUI backend."
                        ) from error
                    continue
            else:
                ok, frame = frame_source.read()
                if not ok or frame is None:
                    raise RuntimeError(
                        f"{camera_name} stopped returning video frames."
                    )

            frame_number += 1
            started = datetime.now()
            points = []
            if update_timer.is_due():
                try:
                    (
                        points,
                        last_inference_ms,
                        preprocessing_ms,
                        postprocessing_ms,
                    ) = predict_video.prepare_and_infer(
                        frame,
                        model,
                        args.threshold,
                        args.max_long_edge,
                    )
                except (RuntimeError, ValueError, TypeError, IndexError, cv2.error) as error:
                    print(
                        f"Inference failed for {camera_name} "
                        f"({type(error).__name__}); keeping the last count."
                    )
                else:
                    last_count = len(points)
                    processing_ms = (
                        last_inference_ms + preprocessing_ms + postprocessing_ms
                    )
                    last_processing_fps = (
                        1000.0 / processing_ms if processing_ms > 0 else 0.0
                    )
            crowd_status = (
                predict_video.status_for_count(
                    last_count,
                    args.low_max_count,
                    args.moderate_max_count,
                )
                if last_count is not None
                else "WAITING FOR COUNT"
            )
            predict_video.draw_live_overlay(
                frame,
                points,
                "CONNECTED",
                frame_number,
                started.strftime("%Y-%m-%d %H:%M:%S"),
                last_inference_ms,
                last_processing_fps,
                crowd_status,
                marker_radius=args.marker_radius,
                marker_points=points,
                display_count=last_count if last_count is not None else "--",
                next_update_in=update_timer.seconds_until_due(),
            )
            window_created, should_quit = _show_frame(frame, window_created)
            if should_quit:
                break
    finally:
        if rtsp_reader is not None:
            if not rtsp_reader.stop():
                raise RuntimeError("The RTSP frame reader did not stop cleanly.")
        if frame_source is not None:
            frame_source.release()
        cv2.destroyAllWindows()


def _run_usb_camera(model, args):
    try:
        capture = cv2.VideoCapture(1)
    except cv2.error as error:
        raise RuntimeError("Could not initialize USB camera index 1.") from error
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            "Could not open USB camera index 1. Check the camera connection, "
            "permissions, and whether another application is using it."
        )
    _run_live_frames(capture, model, args, "USB camera")


def _run_rtsp_camera(rtsp_url, model, args):
    source = predict_video.resolve_rtsp_source(
        SimpleNamespace(source=rtsp_url, source_env="")
    )
    if not predict_video.ffmpeg_backend_available():
        raise RuntimeError(
            "RTSP inference requires OpenCV built with the FFmpeg backend."
        )
    if not hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC") or not hasattr(
        cv2, "CAP_PROP_READ_TIMEOUT_MSEC"
    ):
        raise RuntimeError(
            "The installed OpenCV version does not support bounded RTSP "
            "connection timeouts."
        )

    reader = predict_video.LatestFrameReader(
        source,
        args.reconnect_interval,
        args.max_reconnect_attempts,
        args.open_timeout_ms,
        args.read_timeout_ms,
    )
    reader.start()
    print("Connecting to RTSP camera. Press q to stop.")
    _run_live_frames(None, model, args, "RTSP camera", rtsp_reader=reader)


def main():
    config = load_config()
    source_selection = prompt_selection(
        "Select input source:",
        ("Recorded video", "RTSP camera", "USB camera"),
    )
    if source_selection is None:
        return

    video_path = None
    if source_selection == 1:
        video_selection = prompt_selection(
            "Select a recorded video:",
            config["recorded_videos"],
        )
        if video_selection is None:
            return
        video_path = Path(config["recorded_videos"][video_selection - 1])
        if not video_path.is_file():
            raise FileNotFoundError(f"Recorded video does not exist: {video_path}")
    elif source_selection == 2 and not config["rtsp_url"].strip():
        raise ValueError(
            "Set 'rtsp_url' in configs/inference_test.yaml before selecting RTSP."
        )

    device_selection = prompt_selection("Select inference device:", ("CPU", "GPU"))
    if device_selection is None:
        return
    device = select_device(device_selection)

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint does not exist: {CHECKPOINT_PATH}"
        )
    args = predict_video.parse_args([])
    print(f"Loading the fine-tuned checkpoint on {device}...")
    model = predict_video.load_model(CHECKPOINT_PATH, device)

    if source_selection == 1:
        _run_recorded_video(video_path, model, args)
    elif source_selection == 2:
        _run_rtsp_camera(config["rtsp_url"], model, args)
    else:
        _run_usb_camera(model, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInference test stopped.")
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}")
