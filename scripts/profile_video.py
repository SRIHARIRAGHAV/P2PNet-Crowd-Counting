"""Profile the complete P2PNet video pipeline on a bounded frame sample."""

import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure P2PNet capture, inference, tracking, drawing, and writing."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=MODEL_ROOT / "dataset" / "video" / "One person.mp4",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            MODEL_ROOT
            / "outputs"
            / "finetuning_jhu"
            / "run02"
            / "checkpoints"
            / "best_mae.pth"
        ),
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--max-long-edge", type=int, default=1024)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--interop-threads", type=int, default=1)
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODEL_ROOT / "outputs" / "cpu_profile",
    )
    parser.add_argument(
        "--video-output",
        type=Path,
        help="Annotated output video path; defaults to a timestamped file in output-dir.",
    )
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--display", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup cannot be negative.")
    if args.max_frames < 1:
        parser.error("--max-frames must be at least 1.")
    if args.max_long_edge < 128:
        parser.error("--max-long-edge must be at least 128.")
    if not math.isfinite(args.threshold) or not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    if args.threads < 1 or args.interop_threads < 1:
        parser.error("PyTorch thread counts must be at least 1.")
    if args.opencv_threads < 0:
        parser.error("--opencv-threads cannot be negative.")
    if args.frame_skip < 1:
        parser.error("--frame-skip must be at least 1.")
    return args


def _mean(values):
    return statistics.fmean(values) if values else 0.0


def _load_postprocessor(args):
    from predict_video import build_postprocessor, parse_args as parse_video_args

    video_args = parse_video_args([])
    video_args.threshold = args.threshold
    video_args.frame_skip = args.frame_skip
    video_args.max_long_edge = args.max_long_edge
    video_args.threads = args.threads
    video_args.interop_threads = args.interop_threads
    video_args.opencv_threads = args.opencv_threads
    return build_postprocessor(video_args), video_args


def main(argv=None):
    args = parse_args(argv)
    input_path = args.input.resolve()
    checkpoint_path = args.checkpoint.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    from inference.performance import ProcessResourceMonitor
    from inference.run_frames import resize_dimensions
    from predict_video import draw_overlay, load_model, prepare_and_infer

    postprocessor, runtime_args = _load_postprocessor(args)
    torch.set_num_threads(runtime_args.threads)
    torch.set_num_interop_threads(runtime_args.interop_threads)
    if runtime_args.opencv_threads:
        cv2.setNumThreads(runtime_args.opencv_threads)

    device = torch.device("cpu")
    model = load_model(checkpoint_path, device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open input video: {input_path}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(source_fps) or source_fps <= 0:
        source_fps = 25.0
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    resource_monitor = ProcessResourceMonitor()
    try:
        for _ in range(args.warmup):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(
                    "The input video ended before all warm-up frames were read."
                )
            prepare_and_infer(
                frame,
                model,
                args.threshold,
                runtime_args.max_long_edge,
            )
        resources_before = resource_monitor.sample()

        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        csv_path = args.output_dir / f"profile_{run_name}.csv"
        json_path = args.output_dir / f"profile_{run_name}.json"
        video_path = None
        writer = None
        if not args.no_video:
            video_path = (
                args.video_output.resolve()
                if args.video_output is not None
                else args.output_dir / f"annotated_{run_name}.mp4"
            )
            video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (frame_width, frame_height),
            )
            if not writer.isOpened():
                capture.release()
                raise RuntimeError(f"Could not open output video: {video_path}")

        records = []
        inference_latencies = []
        detection_total = 0
        inference_frame_count = 0
        input_size = None
        run_started = time.perf_counter()
        try:
            for measured_index in range(args.max_frames):
                frame_started = time.perf_counter()
                capture_started = time.perf_counter()
                ok, frame = capture.read()
                capture_ms = (time.perf_counter() - capture_started) * 1000.0
                if not ok:
                    break

                frame_number = args.warmup + measured_index + 1
                stage_timings = {}
                if measured_index % args.frame_skip == 0:
                    points, inference_ms, preprocessing_ms, postprocessing_ms = (
                        prepare_and_infer(
                            frame,
                            model,
                            args.threshold,
                            runtime_args.max_long_edge,
                            postprocessor,
                            stage_timings,
                        )
                    )
                    inference_latencies.append(inference_ms)
                    inference_frame_count += 1
                    detection_count = len(points)
                    detection_total += detection_count
                    marker_points = postprocessor.tracked_points
                    if input_size is None:
                        input_size = list(
                            resize_dimensions(
                                frame.shape[1],
                                frame.shape[0],
                                runtime_args.max_long_edge,
                            )
                        )
                else:
                    points = np.empty((0, 2), dtype=np.float32)
                    inference_ms = 0.0
                    preprocessing_ms = 0.0
                    postprocessing_ms = 0.0
                    tracking_started = time.perf_counter()
                    marker_points = postprocessor.advance()
                    stage_timings["tracking_ms"] = (
                        time.perf_counter() - tracking_started
                    ) * 1000.0
                    stage_timings["model_postprocessing_ms"] = 0.0
                    detection_count = 0

                drawing_started = time.perf_counter()
                annotated = frame.copy()
                draw_overlay(
                    annotated,
                    points,
                    frame_number,
                    f"{frame_number / source_fps:.2f}s",
                    "INFERENCE" if inference_ms else "TRACKING",
                    marker_points=marker_points,
                )
                drawing_ms = (time.perf_counter() - drawing_started) * 1000.0

                writing_started = time.perf_counter()
                if writer is not None:
                    writer.write(annotated)
                writing_ms = (time.perf_counter() - writing_started) * 1000.0

                display_ms = 0.0
                should_stop = False
                if args.display:
                    display_started = time.perf_counter()
                    cv2.imshow("P2PNet CPU profile", annotated)
                    should_stop = cv2.waitKey(1) & 0xFF == ord("q")
                    display_ms = (time.perf_counter() - display_started) * 1000.0

                total_ms = (time.perf_counter() - frame_started) * 1000.0
                records.append({
                    "frame_number": frame_number,
                    "actual_detection_count": detection_count,
                    "track_ids": json.dumps(
                        postprocessor.track_ids,
                        separators=(",", ":"),
                    ),
                    "capture_ms": capture_ms,
                    "preprocessing_ms": preprocessing_ms,
                    "inference_ms": inference_ms,
                    "model_postprocessing_ms": stage_timings[
                        "model_postprocessing_ms"
                    ],
                    "tracking_ms": stage_timings["tracking_ms"],
                    "drawing_ms": drawing_ms,
                    "writing_ms": writing_ms,
                    "display_ms": display_ms,
                    "total_end_to_end_ms": total_ms,
                })
                if should_stop:
                    break
        finally:
            if writer is not None:
                writer.release()
            capture.release()
            if args.display:
                cv2.destroyAllWindows()

        resources_after = resource_monitor.sample()
        elapsed_seconds = time.perf_counter() - run_started
        if not records:
            raise RuntimeError("No measured video frames were available.")

        stage_names = (
            "capture_ms",
            "preprocessing_ms",
            "inference_ms",
            "model_postprocessing_ms",
            "tracking_ms",
            "drawing_ms",
            "writing_ms",
            "display_ms",
            "total_end_to_end_ms",
        )
        stage_averages = {
            name: _mean([record[name] for record in records])
            for name in stage_names
        }
        measured_count = len(records)
        summary = {
            "input": str(input_path),
            "checkpoint": str(checkpoint_path),
            "device": str(device),
            "host_platform": platform.platform(),
            "logical_processor_count": os.cpu_count(),
            "input_video_resolution": [frame_width, frame_height],
            "model_input_resolution": input_size,
            "pytorch_version": torch.__version__,
            "opencv_version": cv2.__version__,
            "pytorch_threads": torch.get_num_threads(),
            "pytorch_interop_threads": torch.get_num_interop_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "warmup_frames": args.warmup,
            "measured_frames": measured_count,
            "inference_frames": inference_frame_count,
            "frame_skip": args.frame_skip,
            "detection_count_total": detection_total,
            "detection_count_average_per_inference": (
                detection_total / inference_frame_count
                if inference_frame_count else 0.0
            ),
            "average_inference_latency_ms": _mean(inference_latencies),
            "inference_compute_fps": (
                1000.0 / _mean(inference_latencies)
                if _mean(inference_latencies) > 0 else 0.0
            ),
            "inference_rate_fps": (
                inference_frame_count / elapsed_seconds
                if elapsed_seconds > 0 else 0.0
            ),
            "display_fps": (
                measured_count / elapsed_seconds
                if args.display and elapsed_seconds > 0 else None
            ),
            "end_to_end_fps": (
                measured_count / elapsed_seconds
                if elapsed_seconds > 0 else 0.0
            ),
            "elapsed_seconds": elapsed_seconds,
            "average_stage_ms_per_measured_frame": stage_averages,
            "resources_before_measured_frames": resources_before,
            "resources_after_measured_frames": resources_after,
            "process_cpu_percent_of_logical_capacity": resources_after[
                "cpu_percent"
            ],
            "process_ram_mb": resources_after["memory_mb"],
            "process_peak_ram_mb": resources_after["peak_memory_mb"],
            "system_ram_mb": resources_after["system_memory_mb"],
            "available_system_ram_mb": resources_after[
                "available_system_memory_mb"
            ],
            "system_ram_load_percent": resources_after[
                "system_memory_load_percent"
            ],
            "process_page_fault_count": resources_after["page_fault_count"],
            "annotated_video": str(video_path) if video_path is not None else None,
            "per_frame_csv": str(csv_path),
        }
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer_csv = csv.DictWriter(csv_file, fieldnames=records[0].keys())
            writer_csv.writeheader()
            writer_csv.writerows(records)
        with json_path.open("w", encoding="utf-8") as json_file:
            json.dump(summary, json_file, indent=2)

        print(json.dumps(summary, indent=2))
        print(f"Per-frame metrics: {csv_path}")
        print(f"Summary: {json_path}")
    finally:
        capture.release()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
