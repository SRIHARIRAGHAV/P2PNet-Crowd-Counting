import time
from pathlib import Path

import cv2


CAMERA_INDEX = 1
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "weights"
    / "pose"
    / "yolov8s-pose.pt"
)


def main():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "The live pose demo requires ultralytics. Install it in this "
            "Python environment with: python -m pip install ultralytics"
        ) from exc

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Pose model weights not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}.")

    print(f"Using camera index: {CAMERA_INDEX}")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Camera opened but no frame was received.")

            start_time = time.perf_counter()
            results = model.predict(frame, device="cpu", verbose=False)
            inference_time = time.perf_counter() - start_time

            result = results[0]
            person_count = len(result.boxes) if result.boxes is not None else 0
            annotated_frame = result.plot()
            fps = 1.0 / inference_time if inference_time > 0 else 0.0

            cv2.putText(
                annotated_frame,
                f"People: {person_count}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                annotated_frame,
                f"Inference FPS: {fps:.2f}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                annotated_frame,
                f"Latency: {inference_time * 1000:.1f} ms",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("YOLOv8s-Pose - USB Camera - CPU", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released.")
        print("Pose detection stopped.")


if __name__ == "__main__":
    main()
