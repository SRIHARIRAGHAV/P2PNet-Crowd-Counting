"""Run one P2PNet frame from project root."""

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from integration.inference_adapter import initialize_model, predict_frame, shutdown


def main():
    parser = argparse.ArgumentParser(description="Run one P2PNet frame.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--camera-id", default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error(f"Could not read image: {args.image}")
    try:
        initialize_model({
            "checkpoint": args.checkpoint,
            "device": args.device,
            "confidence_threshold": args.threshold,
            "max_long_edge": 1024,
            "duplicate_suppression": False,
            "cpu_threads": args.threads,
        })
        print(json.dumps(
            predict_frame(frame, camera_id=args.camera_id),
            indent=2,
            sort_keys=True,
        ))
    finally:
        shutdown()


if __name__ == "__main__":
    main()
