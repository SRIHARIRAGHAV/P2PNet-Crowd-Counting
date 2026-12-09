"""Compare PyTorch and ONNX Runtime on the same recorded video frames."""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch


MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    MODEL_ROOT / "outputs" / "finetuning_jhu" / "run02" / "checkpoints"
    / "best_mae.pth"
)
DEFAULT_MODEL = MODEL_ROOT / "outputs" / "onnx" / "p2pnet_best_mae.onnx"
DEFAULT_OUTPUT_DIR = MODEL_ROOT / "outputs" / "onnx"

sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(MODEL_ROOT / "original_repo"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare PyTorch and ONNX Runtime using the same decoded video frames, "
            "preprocessing, CPU threads, and post-processing."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--onnx-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-long-edge", type=int, default=1024)
    parser.add_argument("--input-width", type=int, default=1024)
    parser.add_argument("--input-height", type=int, default=576)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error("--frames must be at least 1.")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative.")
    if args.threads < 1:
        parser.error("--threads must be at least 1.")
    if args.max_long_edge < 128:
        parser.error("--max-long-edge must be at least 128.")
    if args.input_width < 32 or args.input_height < 32:
        parser.error("--input-width and --input-height must be at least 32.")
    if (
        not math.isfinite(args.threshold)
        or not 0.0 <= args.threshold <= 1.0
    ):
        parser.error("--threshold must be between 0 and 1.")
    return args


def _read_frames(video_path, frame_limit, expected_size, max_long_edge):
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not open input video '{video_path}'.")

    frames = []
    try:
        while len(frames) < frame_limit:
            ok, frame = capture.read()
            if not ok:
                break
            width, height = frame.shape[1], frame.shape[0]
            from inference.run_frames import resize_dimensions

            actual_size = resize_dimensions(width, height, max_long_edge)
            if actual_size != expected_size:
                raise ValueError(
                    "The benchmark requires every frame to resize to "
                    f"{expected_size[0]}x{expected_size[1]}, but the video "
                    f"produces {actual_size[0]}x{actual_size[1]}."
                )
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) != frame_limit:
        raise RuntimeError(
            f"Requested {frame_limit} frames, but only {len(frames)} could be read."
        )
    return frames


def _postprocessor_args(threshold, max_long_edge):
    return SimpleNamespace(
        frame_skip=1,
        max_long_edge=max_long_edge,
        confidence_threshold=None,
        threshold=threshold,
        no_duplicate_suppression=False,
        duplicate_distance=8.0,
        edge_margin=0,
        perspective_suppression=False,
        no_temporal_tracking=False,
        temporal_confirmation=2,
        temporal_window=3,
        coordinate_alpha=0.6,
        track_max_distance=25.0,
        track_max_missed=5,
        no_count_smoothing=False,
        count_ema_alpha=0.3,
    )


def _raw_outputs(model, frames, max_long_edge):
    from predict_video import prepare_frame_tensor

    raw = []
    for frame in frames:
        samples, original_size, resized_size = prepare_frame_tensor(
            frame,
            max_long_edge,
            torch.device("cpu"),
        )
        with torch.inference_mode():
            outputs = model(samples)
        raw.append(
            {
                "pred_logits": outputs["pred_logits"].detach().cpu().numpy().copy(),
                "pred_points": outputs["pred_points"].detach().cpu().numpy().copy(),
                "original_size": original_size,
                "resized_size": resized_size,
            }
        )
    return raw


def _raw_detection_signature(outputs, threshold):
    logits = outputs["pred_logits"]
    points = outputs["pred_points"]
    scores = torch.softmax(torch.from_numpy(logits), dim=-1)[0, :, 1].numpy()
    original_width, original_height = outputs["original_size"]
    resized_width, resized_height = outputs["resized_size"]
    mapped = points[0].astype(np.float64, copy=True)
    mapped[:, 0] *= float(original_width) / resized_width
    mapped[:, 1] *= float(original_height) / resized_height
    valid = (
        np.isfinite(mapped).all(axis=1)
        & (mapped[:, 0] >= 0)
        & (mapped[:, 0] < original_width)
        & (mapped[:, 1] >= 0)
        & (mapped[:, 1] < original_height)
        & (scores >= threshold)
    )
    return np.flatnonzero(valid), mapped[valid]


def _compare_raw_outputs(torch_outputs, onnx_outputs, threshold):
    totals = {
        "pred_logits": {"sum_abs": 0.0, "count": 0, "max_abs": 0.0},
        "pred_points": {"sum_abs": 0.0, "count": 0, "max_abs": 0.0},
    }
    per_frame = []
    raw_count_mismatches = 0
    shared_coordinate_distances = []

    for frame_index, (torch_output, onnx_output) in enumerate(
        zip(torch_outputs, onnx_outputs),
        start=1,
    ):
        frame_result = {"frame_index": frame_index}
        for output_name in ("pred_logits", "pred_points"):
            torch_values = torch_output[output_name]
            onnx_values = onnx_output[output_name]
            if torch_values.shape != onnx_values.shape:
                raise RuntimeError(
                    f"Raw {output_name} shapes differ on frame {frame_index}: "
                    f"PyTorch {torch_values.shape}, ONNX {onnx_values.shape}."
                )
            difference = np.abs(torch_values - onnx_values)
            totals[output_name]["sum_abs"] += float(difference.sum(dtype=np.float64))
            totals[output_name]["count"] += int(difference.size)
            totals[output_name]["max_abs"] = max(
                totals[output_name]["max_abs"],
                float(difference.max(initial=0.0)),
            )
            frame_result[f"{output_name}_max_abs_difference"] = float(
                difference.max(initial=0.0)
            )
            frame_result[f"{output_name}_mean_abs_difference"] = float(
                difference.mean()
            )

        torch_indices, torch_points = _raw_detection_signature(
            torch_output,
            threshold,
        )
        onnx_indices, onnx_points = _raw_detection_signature(
            onnx_output,
            threshold,
        )
        torch_index_set = set(torch_indices.tolist())
        onnx_index_set = set(onnx_indices.tolist())
        missing_from_onnx = len(torch_index_set - onnx_index_set)
        additional_in_onnx = len(onnx_index_set - torch_index_set)
        raw_count_mismatches += int(
            len(torch_indices) != len(onnx_indices)
            or missing_from_onnx > 0
            or additional_in_onnx > 0
        )
        shared_indices = sorted(torch_index_set & onnx_index_set)
        if shared_indices:
            torch_by_index = dict(zip(torch_indices.tolist(), torch_points))
            onnx_by_index = dict(zip(onnx_indices.tolist(), onnx_points))
            distances = [
                float(
                    np.linalg.norm(torch_by_index[index] - onnx_by_index[index])
                )
                for index in shared_indices
            ]
            shared_coordinate_distances.extend(distances)
        else:
            distances = []

        frame_result.update({
            "pytorch_raw_detection_count": int(len(torch_indices)),
            "onnx_raw_detection_count": int(len(onnx_indices)),
            "missing_raw_detections": missing_from_onnx,
            "additional_raw_detections": additional_in_onnx,
            "shared_detection_max_displacement_px": max(distances, default=0.0),
        })
        per_frame.append(frame_result)

    raw_summary = {
        output_name: {
            "max_absolute_difference": result["max_abs"],
            "mean_absolute_difference": (
                result["sum_abs"] / result["count"]
                if result["count"]
                else 0.0
            ),
        }
        for output_name, result in totals.items()
    }
    return {
        "raw_output_differences": raw_summary,
        "raw_detection_count_or_membership_mismatch_frames": raw_count_mismatches,
        "shared_detection_coordinate_max_displacement_px": max(
            shared_coordinate_distances,
            default=0.0,
        ),
        "shared_detection_coordinate_mean_displacement_px": (
            statistics.mean(shared_coordinate_distances)
            if shared_coordinate_distances
            else 0.0
        ),
        "frames": per_frame,
    }


def _measure_backend(
    backend_name,
    model,
    frames,
    args,
):
    import predict_video
    from inference.performance import ProcessResourceMonitor

    def create_postprocessor():
        return predict_video.build_postprocessor(
            _postprocessor_args(args.threshold, args.max_long_edge)
        )

    warmup_postprocessor = create_postprocessor()
    for index in range(args.warmup):
        predict_video.prepare_and_infer(
            frames[index % len(frames)],
            model,
            args.threshold,
            args.max_long_edge,
            warmup_postprocessor,
        )

    postprocessor = create_postprocessor()
    resource_monitor = ProcessResourceMonitor()
    initial_resources = resource_monitor.sample()
    peak_resident_memory_mb = initial_resources["memory_mb"]
    cpu_samples = []
    preprocessing_times = []
    inference_times = []
    detection_postprocessing_times = []
    tracking_times = []
    total_postprocessing_times = []
    end_to_end_times = []
    final_points = []
    for frame in frames:
        stage_timings = {}
        started = time.perf_counter()
        points, inference_ms, preprocessing_ms, postprocessing_ms = (
            predict_video.prepare_and_infer(
                frame,
                model,
                args.threshold,
                args.max_long_edge,
                postprocessor,
                stage_timings,
            )
        )
        end_to_end_times.append((time.perf_counter() - started) * 1000.0)
        preprocessing_times.append(preprocessing_ms)
        inference_times.append(inference_ms)
        detection_postprocessing_times.append(
            stage_timings["model_postprocessing_ms"]
        )
        tracking_times.append(stage_timings["tracking_ms"])
        total_postprocessing_times.append(postprocessing_ms)
        final_points.append(np.asarray(points, dtype=np.float32).reshape(-1, 2))
        resources = resource_monitor.sample()
        peak_resident_memory_mb = max(
            peak_resident_memory_mb,
            resources["memory_mb"],
        )
        cpu_samples.append(resources["cpu_percent"])

    average_end_to_end_ms = statistics.mean(end_to_end_times)
    average_inference_ms = statistics.mean(inference_times)
    return {
        "backend": backend_name,
        "frames": len(frames),
        "warmup_frames": args.warmup,
        "cpu_threads": args.threads,
        "average_preprocessing_latency_ms": statistics.mean(preprocessing_times),
        "average_model_inference_latency_ms": average_inference_ms,
        "average_detection_postprocessing_latency_ms": statistics.mean(
            detection_postprocessing_times
        ),
        "average_tracking_latency_ms": statistics.mean(tracking_times),
        "average_postprocessing_latency_ms": statistics.mean(
            total_postprocessing_times
        ),
        "average_end_to_end_latency_ms": average_end_to_end_ms,
        "inference_fps": (
            1000.0 / average_inference_ms if average_inference_ms > 0 else 0.0
        ),
        "end_to_end_fps": (
            1000.0 / average_end_to_end_ms
            if average_end_to_end_ms > 0
            else 0.0
        ),
        "average_cpu_percent": statistics.mean(cpu_samples),
        "peak_sampled_resident_memory_mb": peak_resident_memory_mb,
        "postprocessed_detection_counts": [int(len(points)) for points in final_points],
        "postprocessed_points": [points.tolist() for points in final_points],
    }


def _compare_postprocessed(torch_result, onnx_result):
    from scipy.optimize import linear_sum_assignment

    torch_counts = torch_result["postprocessed_detection_counts"]
    onnx_counts = onnx_result["postprocessed_detection_counts"]
    count_differences = [
        abs(torch_count - onnx_count)
        for torch_count, onnx_count in zip(torch_counts, onnx_counts)
    ]
    distances = []
    per_frame = []
    for frame_index, (torch_values, onnx_values) in enumerate(
        zip(
            torch_result["postprocessed_points"],
            onnx_result["postprocessed_points"],
        ),
        start=1,
    ):
        torch_points = np.asarray(torch_values, dtype=np.float64).reshape(-1, 2)
        onnx_points = np.asarray(onnx_values, dtype=np.float64).reshape(-1, 2)
        frame_distances = []
        if len(torch_points) and len(onnx_points):
            cost = np.linalg.norm(
                torch_points[:, None, :] - onnx_points[None, :, :],
                axis=2,
            )
            rows, columns = linear_sum_assignment(cost)
            frame_distances = cost[rows, columns].tolist()
            distances.extend(frame_distances)
        per_frame.append({
            "frame_index": frame_index,
            "pytorch_postprocessed_detection_count": len(torch_points),
            "onnx_postprocessed_detection_count": len(onnx_points),
            "postprocessed_detection_count_difference": int(
                count_differences[frame_index - 1]
            ),
            "matched_coordinate_max_displacement_px": max(
                frame_distances,
                default=0.0,
            ),
            "matched_coordinate_mean_displacement_px": (
                statistics.mean(frame_distances) if frame_distances else 0.0
            ),
        })
    return {
        "postprocessed_count_mismatch_frames": sum(
            difference != 0 for difference in count_differences
        ),
        "maximum_postprocessed_count_difference": max(count_differences, default=0),
        "matched_postprocessed_coordinate_max_displacement_px": max(
            distances,
            default=0.0,
        ),
        "matched_postprocessed_coordinate_mean_displacement_px": (
            statistics.mean(distances) if distances else 0.0
        ),
        "frames": per_frame,
    }


def _write_reports(output_dir, json_path, csv_path, report, overwrite):
    output_dir.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [path for path in (json_path, csv_path) if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite benchmark report(s): "
                + ", ".join(str(path) for path in existing)
                + ". Use --overwrite."
            )

    with json_path.open("w", encoding="utf-8") as result_file:
        json.dump(report, result_file, indent=2)

    summary_fields = [
        "record_type",
        "backend",
        "frame_index",
        "frames",
        "warmup_frames",
        "cpu_threads",
        "average_preprocessing_latency_ms",
        "average_model_inference_latency_ms",
        "average_detection_postprocessing_latency_ms",
        "average_tracking_latency_ms",
        "average_postprocessing_latency_ms",
        "average_end_to_end_latency_ms",
        "inference_fps",
        "end_to_end_fps",
        "average_cpu_percent",
        "peak_sampled_resident_memory_mb",
        "pytorch_raw_detection_count",
        "onnx_raw_detection_count",
        "missing_raw_detections",
        "additional_raw_detections",
        "raw_detection_count_difference",
        "raw_logits_max_abs_difference",
        "raw_logits_mean_abs_difference",
        "raw_points_max_abs_difference",
        "raw_points_mean_abs_difference",
        "shared_detection_max_displacement_px",
        "pytorch_postprocessed_detection_count",
        "onnx_postprocessed_detection_count",
        "postprocessed_detection_count_difference",
        "matched_coordinate_max_displacement_px",
        "matched_coordinate_mean_displacement_px",
    ]
    rows = []
    for result in report["benchmark"]:
        rows.append({
            "record_type": "summary",
            **{
                key: value
                for key, value in result.items()
                if key not in {"postprocessed_detection_counts", "postprocessed_points"}
            },
        })
    raw_frames = report["numerical_validation"]["raw_frames"]
    processed_frames = report["numerical_validation"]["postprocessed_frames"]
    for raw_frame, processed_frame in zip(raw_frames, processed_frames):
        rows.append({
            "record_type": "frame",
            "frame_index": raw_frame["frame_index"],
            "pytorch_raw_detection_count": raw_frame["pytorch_raw_detection_count"],
            "onnx_raw_detection_count": raw_frame["onnx_raw_detection_count"],
            "missing_raw_detections": raw_frame["missing_raw_detections"],
            "additional_raw_detections": raw_frame["additional_raw_detections"],
            "raw_detection_count_difference": abs(
                raw_frame["pytorch_raw_detection_count"]
                - raw_frame["onnx_raw_detection_count"]
            ),
            "raw_logits_max_abs_difference": raw_frame[
                "pred_logits_max_abs_difference"
            ],
            "raw_logits_mean_abs_difference": raw_frame[
                "pred_logits_mean_abs_difference"
            ],
            "raw_points_max_abs_difference": raw_frame[
                "pred_points_max_abs_difference"
            ],
            "raw_points_mean_abs_difference": raw_frame[
                "pred_points_mean_abs_difference"
            ],
            "shared_detection_max_displacement_px": raw_frame[
                "shared_detection_max_displacement_px"
            ],
            "pytorch_postprocessed_detection_count": processed_frame[
                "pytorch_postprocessed_detection_count"
            ],
            "onnx_postprocessed_detection_count": processed_frame[
                "onnx_postprocessed_detection_count"
            ],
            "postprocessed_detection_count_difference": processed_frame[
                "postprocessed_detection_count_difference"
            ],
            "matched_coordinate_max_displacement_px": processed_frame[
                "matched_coordinate_max_displacement_px"
            ],
            "matched_coordinate_mean_displacement_px": processed_frame[
                "matched_coordinate_mean_displacement_px"
            ],
        })
    with csv_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    video_path = args.input.resolve()
    checkpoint_path = args.checkpoint.resolve()
    onnx_model_path = args.onnx_model.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"P2PNet checkpoint does not exist: {checkpoint_path}")
    if not onnx_model_path.is_file():
        raise FileNotFoundError(f"ONNX model does not exist: {onnx_model_path}")

    expected_size = (args.input_width, args.input_height)
    frames = _read_frames(
        video_path,
        args.frames,
        expected_size,
        args.max_long_edge,
    )
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    from predict_video import load_model

    print("Collecting PyTorch raw outputs and benchmark timings.")
    torch_model = load_model(
        checkpoint_path,
        torch.device("cpu"),
        print,
        "pytorch",
        onnx_model_path,
        args.threads,
    )
    torch_raw = _raw_outputs(torch_model, frames, args.max_long_edge)
    torch_benchmark = _measure_backend("pytorch", torch_model, frames, args)
    del torch_model

    print("Collecting ONNX Runtime raw outputs and benchmark timings.")
    onnx_model = load_model(
        checkpoint_path,
        torch.device("cpu"),
        print,
        "onnx",
        onnx_model_path,
        args.threads,
    )
    onnx_raw = _raw_outputs(onnx_model, frames, args.max_long_edge)
    onnx_benchmark = _measure_backend("onnxruntime-cpu", onnx_model, frames, args)
    del onnx_model

    raw_comparison = _compare_raw_outputs(torch_raw, onnx_raw, args.threshold)
    postprocessed_comparison = _compare_postprocessed(
        torch_benchmark,
        onnx_benchmark,
    )
    raw_frames = raw_comparison.pop("frames")
    processed_frames = postprocessed_comparison.pop("frames")

    torch_fps = torch_benchmark["end_to_end_fps"]
    onnx_fps = onnx_benchmark["end_to_end_fps"]
    torch_inference_fps = torch_benchmark["inference_fps"]
    onnx_inference_fps = onnx_benchmark["inference_fps"]
    end_to_end_gain_pct = (
        100.0 * (onnx_fps / torch_fps - 1.0) if torch_fps else 0.0
    )
    inference_gain_pct = (
        100.0 * (onnx_inference_fps / torch_inference_fps - 1.0)
        if torch_inference_fps
        else 0.0
    )
    max_logits_difference = raw_comparison["raw_output_differences"][
        "pred_logits"
    ]["max_absolute_difference"]
    max_points_difference = raw_comparison["raw_output_differences"][
        "pred_points"
    ]["max_absolute_difference"]
    numerical_behavior_preserved = (
        max_logits_difference <= 1e-3
        and max_points_difference <= 1e-3
        and raw_comparison[
            "raw_detection_count_or_membership_mismatch_frames"
        ] == 0
        and raw_comparison[
            "shared_detection_coordinate_max_displacement_px"
        ] <= 1.0
        and postprocessed_comparison["postprocessed_count_mismatch_frames"] == 0
        and postprocessed_comparison[
            "matched_postprocessed_coordinate_max_displacement_px"
        ] <= 1.0
    )
    measurable_speedup = inference_gain_pct > 1.0 and end_to_end_gain_pct > 1.0
    recommendation = (
        "ONNX Runtime CPU is recommended as an optional backend for this "
        "checkpoint, resolution, video, and thread setting."
        if numerical_behavior_preserved and measurable_speedup
        else "Keep PyTorch as the recommended backend; ONNX did not meet both "
        "the numerical-equivalence and measurable-speedup criteria."
    )

    report = {
        "settings": {
            "video": str(video_path),
            "checkpoint": str(checkpoint_path),
            "onnx_model": str(onnx_model_path),
            "frames": args.frames,
            "warmup_frames_per_backend": args.warmup,
            "input_resolution": [args.input_width, args.input_height],
            "max_long_edge": args.max_long_edge,
            "cpu_threads_per_backend": args.threads,
            "pytorch_interop_threads": 1,
            "onnx_inter_op_threads": 1,
            "confidence_threshold": args.threshold,
        },
        "benchmark": [
            {
                key: value
                for key, value in torch_benchmark.items()
                if key not in {"postprocessed_points"}
            },
            {
                key: value
                for key, value in onnx_benchmark.items()
                if key not in {"postprocessed_points"}
            },
        ],
        "numerical_validation": {
            **raw_comparison,
            **postprocessed_comparison,
            "raw_frames": raw_frames,
            "postprocessed_frames": processed_frames,
            "criteria": {
                "maximum_raw_absolute_difference": 1e-3,
                "maximum_detection_displacement_px": 1.0,
                "maximum_end_to_end_speedup_threshold_percent": 1.0,
                "maximum_inference_speedup_threshold_percent": 1.0,
            },
            "detection_behavior_preserved": numerical_behavior_preserved,
        },
        "performance_comparison": {
            "inference_fps_gain_percent": inference_gain_pct,
            "end_to_end_fps_gain_percent": end_to_end_gain_pct,
            "measurable_speedup": measurable_speedup,
        },
        "recommendation": recommendation,
    }

    output_dir = args.output_dir.resolve()
    json_path = output_dir / "benchmark_comparison.json"
    csv_path = output_dir / "benchmark_comparison.csv"
    _write_reports(output_dir, json_path, csv_path, report, args.overwrite)
    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")
    print(f"PyTorch inference FPS: {torch_inference_fps:.3f}")
    print(f"ONNX Runtime inference FPS: {onnx_inference_fps:.3f}")
    print(f"PyTorch end-to-end FPS: {torch_fps:.3f}")
    print(f"ONNX Runtime end-to-end FPS: {onnx_fps:.3f}")
    print(f"Recommendation: {recommendation}")


if __name__ == "__main__":
    main()
