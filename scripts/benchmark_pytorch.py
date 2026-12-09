"""Run a bounded PyTorch-only steady-state frame benchmark."""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from inference.predictor import P2PNetPredictor
from inference.performance import ProcessResourceMonitor


def main():
    parser = argparse.ArgumentParser(description="Benchmark P2PNet PyTorch inference.")
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=(
            PROJECT_ROOT
            / "dataset"
            / "crowd_counting"
            / "images"
            / "annotated"
            / "frame_0001_0.00s.jpg"
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "release" / "weights" / "p2pnet_final.pth")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-long-edge", type=int, default=1024)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1 or args.threads < 1:
        parser.error(
            "warmup must be non-negative; iterations and threads must be positive."
        )

    frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error(f"Could not read image: {args.image}")

    predictor = P2PNetPredictor(
        args.checkpoint,
        args.device,
        threshold=args.threshold,
        max_long_edge=args.max_long_edge,
        duplicate_suppression=False,
        cpu_threads=args.threads,
    )
    try:
        for _ in range(args.warmup):
            predictor.predict_frame(frame, "benchmark")

        full_times = []
        inference_times = []
        resource_monitor = ProcessResourceMonitor()
        cpu_utilization = []
        process_memory = []
        peak_process_memory = 0.0
        if predictor.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(predictor.device)
        last_result = None
        for _ in range(args.iterations):
            started = time.perf_counter()
            last_result = predictor.predict_frame(frame, "benchmark")
            full_times.append((time.perf_counter() - started) * 1000.0)
            inference_times.append(last_result["inference_time_ms"])
            resources = resource_monitor.sample()
            cpu_utilization.append(resources["cpu_percent"])
            process_memory.append(resources["memory_mb"])
            peak_process_memory = max(
                peak_process_memory,
                resources["peak_memory_mb"],
            )

        def percentile(values, fraction):
            ordered = sorted(values)
            return ordered[int(round((len(ordered) - 1) * fraction))]

        result = {
            "device": str(predictor.device),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu": platform.processor() or platform.machine(),
            "logical_processors": os.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "input_shape": [frame.shape[0], frame.shape[1], frame.shape[2]],
            "checkpoint": str(args.checkpoint.resolve()),
            "warmup_iterations": args.warmup,
            "iterations": args.iterations,
            "confidence_threshold": args.threshold,
            "cpu_threads": torch.get_num_threads(),
            "average_full_pipeline_ms": statistics.mean(full_times),
            "median_full_pipeline_ms": statistics.median(full_times),
            "p95_full_pipeline_ms": percentile(full_times, 0.95),
            "full_pipeline_fps": 1000.0 / statistics.mean(full_times),
            "average_inference_ms": statistics.mean(inference_times),
            "median_inference_ms": statistics.median(inference_times),
            "p95_inference_ms": percentile(inference_times, 0.95),
            "inference_fps": 1000.0 / statistics.mean(inference_times),
            "average_process_cpu_utilization_percent": statistics.mean(
                cpu_utilization
            ),
            "peak_process_memory_mb": max(process_memory + [peak_process_memory]),
            "gpu_utilization_percent": None,
            "peak_gpu_memory_mb": (
                torch.cuda.max_memory_allocated(predictor.device) / (1024 ** 2)
                if predictor.device.type == "cuda"
                else None
            ),
        }
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        predictor.shutdown()


if __name__ == "__main__":
    main()
