"""Compare fine-tuned and pretrained predictions for false-positive analysis.

The module reuses the P2PNet model to generate diagnostic counts and reports.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = MODEL_ROOT / "original_repo"
sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(REPOSITORY))

from inference.device import resolve_device
from inference.run_frames import image_tensor
from models import build_model


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
DEFAULT_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Diagnose P2PNet false positives without changing model weights."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODEL_ROOT / "outputs" / "finetuning_jhu" / "run02" / "checkpoints" / "best_mae.pth",
    )
    parser.add_argument(
        "--compare-checkpoint",
        type=Path,
        default=REPOSITORY / "weights" / "SHTechA.pth",
    )
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODEL_ROOT / "outputs" / "false_positive_analysis",
    )
    parser.add_argument("--matching-radius", type=float, default=15.0)
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--max-long-edge", type=int, default=1024)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "cuda:0"), default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--record", action="store_true")
    return parser.parse_args(argv)


def load_model(checkpoint_path, device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError("P2PNet checkpoint does not exist: {}".format(checkpoint_path))
    model = build_model(SimpleNamespace(backbone="vgg16_bn", row=2, line=2), training=False)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def prepare_and_infer(frame_bgr, model, device, max_long_edge):
    original = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    original_width, original_height = original.size
    scale = min(1.0, float(max_long_edge) / max(original.size))
    resized_width = max(128, int(original_width * scale))
    resized_height = max(128, int(original_height * scale))
    resized_width = max(128, (resized_width // 128) * 128)
    resized_height = max(128, (resized_height // 128) * 128)
    prepared = original.resize((resized_width, resized_height), Image.BILINEAR) if original.size != (resized_width, resized_height) else original

    samples = image_tensor(prepared).unsqueeze(0).to(device)
    with torch.inference_mode():
        outputs = model(samples)
        scores = torch.softmax(outputs["pred_logits"].float(), dim=-1)[0, :, 1].detach().cpu().numpy()
        points = outputs["pred_points"].float()[0].detach().cpu().numpy()

    x_scale = float(original_width) / resized_width
    y_scale = float(original_height) / resized_height
    original_points = np.asarray([[point[0] * x_scale, point[1] * y_scale] for point in points], dtype=np.float32)
    return original_points, scores, (original_width, original_height)


def read_jhu_point_file(path):
    points = []
    with path.open("r", encoding="utf-8-sig") as source:
        for line in source:
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 2:
                continue
            x, y = float(fields[0]), float(fields[1])
            if math.isfinite(x) and math.isfinite(y):
                points.append((x, y))
    return points


def index_ground_truth(path):
    if path is None:
        return {}, False
    if not path.exists():
        raise FileNotFoundError("Ground-truth path does not exist: {}".format(path))

    result = {}
    if path.is_file() and path.suffix.lower() in (".txt", ".ann"):
        result[path.stem] = read_jhu_point_file(path)
        return result, True

    if path.is_file() and path.suffix.lower() == ".csv":
        with path.open("r", newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            fields = {name.lower(): name for name in (reader.fieldnames or [])}
            id_field = next((fields[name] for name in ("frame", "frame_id", "image", "image_id", "identifier") if name in fields), None)
            x_field = next((fields[name] for name in ("x", "head_x", "point_x", "pred_x") if name in fields), None)
            y_field = next((fields[name] for name in ("y", "head_y", "point_y", "pred_y") if name in fields), None)
            if id_field is None:
                raise ValueError("Ground-truth CSV must contain frame/frame_id/image/image_id.")
            if x_field is not None and y_field is not None:
                for row in reader:
                    identifier = str(row[id_field]).strip()
                    result.setdefault(Path(identifier).stem, []).append((float(row[x_field]), float(row[y_field])))
                return result, True
            count_field = next((fields[name] for name in ("count", "ground_truth_count", "gt_count") if name in fields), None)
            if count_field is None:
                raise ValueError("Coordinate-less ground-truth CSV must contain count/ground_truth_count/gt_count.")
            result["_counts"] = {}
            for row in reader:
                identifier = str(row[id_field]).strip()
                result["_counts"][Path(identifier).stem] = int(float(row[count_field]))
            return result, False

    if path.is_dir():
        for candidate in sorted(path.rglob("*")):
            if candidate.is_file() and candidate.suffix.lower() in (".txt", ".ann"):
                result[candidate.stem] = read_jhu_point_file(candidate)
        if not result:
            raise FileNotFoundError("No JHU-style .txt/.ann point annotations found under {}".format(path))
        return result, True

    raise ValueError("Ground-truth must be a .csv, .txt/.ann file, or directory.")


def spatial_match(predictions, ground_truth, radius):
    if not predictions or not ground_truth:
        return [], list(range(len(predictions))), list(range(len(ground_truth)))

    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        pairs = []
        unmatched_predictions = set(range(len(predictions)))
        unmatched_ground_truth = set(range(len(ground_truth)))
        for prediction_index in sorted(unmatched_predictions, key=lambda i: -predictions[i][2]):
            distances = [
                (
                    np.linalg.norm(
                        np.asarray(predictions[prediction_index][:2], dtype=np.float32)
                        - np.asarray(ground_truth[gt_index], dtype=np.float32)
                    ),
                    gt_index,
                )
                for gt_index in unmatched_ground_truth
            ]
            if not distances:
                break
            distance, gt_index = min(distances)
            if distance <= radius:
                pairs.append((prediction_index, gt_index, float(distance)))
                unmatched_predictions.remove(prediction_index)
                unmatched_ground_truth.remove(gt_index)
        return pairs, sorted(unmatched_predictions), sorted(unmatched_ground_truth)

    cost = np.full((len(predictions), len(ground_truth)), 1e6, dtype=np.float64)
    for prediction_index, prediction in enumerate(predictions):
        for gt_index, gt_point in enumerate(ground_truth):
            distance = float(np.linalg.norm(prediction[:2] - gt_point))
            cost[prediction_index, gt_index] = distance
    prediction_indices, gt_indices = linear_sum_assignment(cost)
    pairs = []
    matched_predictions = set()
    unmatched_ground_truth = set(range(len(ground_truth)))
    for prediction_index, gt_index in zip(prediction_indices, gt_indices):
        distance = float(cost[prediction_index, gt_index])
        if distance <= radius:
            pairs.append((int(prediction_index), int(gt_index), distance))
            matched_predictions.add(int(prediction_index))
            unmatched_ground_truth.discard(int(gt_index))
    unmatched_predictions = sorted(set(range(len(predictions))) - matched_predictions)
    return pairs, unmatched_predictions, sorted(unmatched_ground_truth)


def metrics_for_predictions(frame_results, thresholds):
    rows = []
    for threshold in thresholds:
        tp = fp = fn = 0
        abs_errors = []
        for item in frame_results:
            predictions = item["predictions"]
            ground_truth = item["ground_truth"]
            ground_truth_count = item.get("ground_truth_count")
            if ground_truth is not None:
                selected = [prediction for prediction in predictions if prediction[2] > threshold]
                pairs, unmatched_predictions, unmatched_ground_truth = spatial_match(
                    selected, ground_truth, item["matching_radius"]
                )
                tp += len(pairs)
                fp += len(unmatched_predictions)
                fn += len(unmatched_ground_truth)
                abs_errors.append(abs(len(selected) - len(ground_truth)))
            elif ground_truth_count is not None:
                selected = [prediction for prediction in predictions if prediction[2] > threshold]
                abs_errors.append(abs(len(selected) - ground_truth_count))
        precision = tp / float(tp + fp) if tp + fp else 0.0
        recall = tp / float(tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        mae = sum(abs_errors) / len(abs_errors) if abs_errors else None
        rmse = math.sqrt(sum(error * error for error in abs_errors) / len(abs_errors)) if abs_errors else None
        rows.append({
            "threshold": threshold,
            "mae": mae,
            "rmse": rmse,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "predicted_points": sum(
                sum(prediction[2] > threshold for prediction in item["predictions"])
                for item in frame_results
            ),
        })
    return rows


def draw_annotation(canvas, frame_id, ground_truth, predictions, threshold, radius):
    selected = [prediction for prediction in predictions if prediction[2] > threshold]
    pairs, unmatched_predictions, unmatched_ground_truth = spatial_match(
        selected, ground_truth if ground_truth is not None else [], radius
    )
    tp_indices = {pair[0] for pair in pairs}

    for index, prediction in enumerate(selected):
        x, y = int(round(prediction[0])), int(round(prediction[1]))
        confidence = float(prediction[2])
        if ground_truth is not None:
            color = (0, 220, 0) if index in tp_indices else (0, 0, 255)
            outline = (0, 255, 255) if confidence >= 0.80 else (255, 255, 255)
        else:
            color = (0, 255, 255) if confidence >= 0.80 else (0, 165, 255)
            outline = (255, 255, 255)
        cv2.circle(canvas, (x, y), 5, outline, 1)
        cv2.circle(canvas, (x, y), 3, color, -1)
        cv2.putText(canvas, "{:.2f}".format(confidence), (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, outline, 1, cv2.LINE_AA)

    if ground_truth is not None:
        for gt_index in unmatched_ground_truth:
            x, y = int(round(ground_truth[gt_index][0])), int(round(ground_truth[gt_index][1]))
            cv2.drawMarker(canvas, (x, y), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)

    if ground_truth is not None:
        tp = len(pairs)
        fp = len(unmatched_predictions)
        fn = len(unmatched_ground_truth)
        gt_count = len(ground_truth)
    else:
        tp = fp = fn = 0
        gt_count = None
    cv2.rectangle(canvas, (8, 8), (420, 92), (20, 20, 20), -1)
    cv2.putText(canvas, str(frame_id), (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(canvas, "pred={} gt={} TP={} FP={} FN={}".format(
        len(selected), gt_count if gt_count is not None else "-", tp, fp, fn
    ), (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(canvas, "green TP  red FP  magenta FN  white/yellow confidence outline",
                (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return tp, fp, fn


def resolve_ground_truth_key(identifier, ground_truth):
    if identifier in ground_truth:
        return identifier
    stem = Path(identifier).stem
    if stem in ground_truth:
        return stem
    return None


def process_images(input_paths, model, device, args, ground_truth, has_point_gt, output_dir, model_label):
    annotated_dir = output_dir / "annotated_images" / model_label
    annotated_dir.mkdir(parents=True, exist_ok=True)
    frame_results = []
    prediction_rows = []
    for input_index, input_path in enumerate(input_paths):
        with Image.open(str(input_path)) as opened:
            frame = cv2.cvtColor(np.asarray(opened.convert("RGB")), cv2.COLOR_RGB2BGR)
        points, scores, dimensions = prepare_and_infer(frame, model, device, args.max_long_edge)
        predictions = [(float(point[0]), float(point[1]), float(score)) for point, score in zip(points, scores)]
        identifier = input_path.stem if len(input_paths) > 1 else input_path.name
        gt_key = resolve_ground_truth_key(identifier, ground_truth) if has_point_gt else None
        gt_points = np.asarray(ground_truth[gt_key], dtype=np.float32) if gt_key is not None else None
        frame_results.append({
            "identifier": identifier,
            "image_path": str(input_path),
            "dimensions": dimensions,
            "predictions": predictions,
            "ground_truth": gt_points,
            "ground_truth_count": (
                ground_truth["_counts"].get(identifier)
                if "_counts" in ground_truth
                else (len(gt_points) if gt_points is not None else None)
            ),
            "matching_radius": args.matching_radius,
        })

        selected = [prediction for prediction in predictions if prediction[2] > 0.5]
        pairs, unmatched_predictions, unmatched_ground_truth = spatial_match(
            selected, gt_points if gt_points is not None else [], args.matching_radius
        )
        selected_original_indices = [
            prediction_index
            for prediction_index, prediction in enumerate(predictions)
            if prediction[2] > 0.5
        ]
        matched_original_indices = {
            selected_original_indices[pair[0]] for pair in pairs
        }
        unmatched_original_indices = {
            selected_original_indices[pair[0]]
            for pair in unmatched_predictions
        }
        canvas = frame.copy()
        draw_annotation(canvas, identifier, gt_points, predictions, 0.5, args.matching_radius)
        annotation_path = annotated_dir / "{}.jpg".format(identifier.replace("/", "_"))
        if not cv2.imwrite(str(annotation_path), canvas):
            raise OSError("Could not save visualization {}".format(annotation_path))

        for pred_index, prediction in enumerate(predictions):
            status = "below_threshold" if prediction[2] <= 0.5 else "unmatched"
            if gt_points is not None:
                if pred_index in matched_original_indices:
                    status = "true_positive"
                elif pred_index in unmatched_original_indices:
                    status = "false_positive"
                else:
                    status = "below_threshold"
            prediction_rows.append({
                "model": model_label,
                "frame_id": identifier,
                "prediction_index": pred_index,
                "x": prediction[0],
                "y": prediction[1],
                "confidence": prediction[2],
                "status_at_0.50": status,
                "image_width": dimensions[0],
                "image_height": dimensions[1],
                "predicted_count": len(selected),
                "ground_truth_count": len(gt_points) if gt_points is not None else "",
                "false_positive_count": len(unmatched_predictions) if gt_points is not None else "",
                "false_negative_count": len(unmatched_ground_truth) if gt_points is not None else "",
                "visual_evidence_category": "unclassified",
                "annotation_path": str(annotation_path),
            })
    return frame_results, prediction_rows


def process_video(input_path, model, device, args, ground_truth, has_point_gt, output_dir, model_label):
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise FileNotFoundError("Could not open video {}".format(input_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_dir = output_dir / "diagnostic_videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = video_dir / "{}_{}.mp4".format(input_path.stem, model_label)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise OSError("Could not open diagnostic video {}".format(video_path))

    frame_results = []
    prediction_rows = []
    frame_index = 0
    processed = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % args.frame_skip:
            frame_index += 1
            continue
        if args.max_frames and processed >= args.max_frames:
            break
        points, scores, dimensions = prepare_and_infer(frame, model, device, args.max_long_edge)
        predictions = [(float(point[0]), float(point[1]), float(score)) for point, score in zip(points, scores)]
        identifier = "frame_{:06d}".format(frame_index)
        gt_key = resolve_ground_truth_key(identifier, ground_truth) if has_point_gt else None
        gt_points = np.asarray(ground_truth[gt_key], dtype=np.float32) if gt_key is not None else None
        canvas = frame.copy()
        tp, fp, fn = draw_annotation(canvas, identifier, gt_points, predictions, 0.5, args.matching_radius)
        writer.write(canvas)

        selected = [prediction for prediction in predictions if prediction[2] > 0.5]
        if "_counts" in ground_truth:
            ground_truth_count = (
                ground_truth["_counts"].get(identifier)
                if identifier in ground_truth["_counts"]
                else ground_truth["_counts"].get(str(frame_index))
            )
        else:
            ground_truth_count = len(gt_points) if gt_points is not None else None
        frame_results.append({
            "identifier": identifier,
            "image_path": "{}#{}".format(input_path, frame_index),
            "dimensions": dimensions,
            "predictions": predictions,
            "ground_truth": gt_points,
            "ground_truth_count": ground_truth_count,
            "matching_radius": args.matching_radius,
        })
        for prediction_index, prediction in enumerate(predictions):
            status = "below_threshold" if prediction[2] <= 0.5 else "unmatched"
            if gt_points is not None:
                pairs, unmatched_predictions, _ = spatial_match(
                    selected, gt_points, args.matching_radius
                )
                selected_original_indices = [
                    index
                    for index, candidate in enumerate(predictions)
                    if candidate[2] > 0.5
                ]
                matched_original_indices = {
                    selected_original_indices[pair[0]] for pair in pairs
                }
                unmatched_original_indices = {
                    selected_original_indices[pair[0]]
                    for pair in unmatched_predictions
                }
                if prediction_index in matched_original_indices:
                    status = "true_positive"
                elif prediction_index in unmatched_original_indices:
                    status = "false_positive"
            prediction_rows.append({
                "model": model_label,
                "frame_id": identifier,
                "prediction_index": prediction_index,
                "x": prediction[0],
                "y": prediction[1],
                "confidence": prediction[2],
                "status_at_0.50": status,
                "image_width": dimensions[0],
                "image_height": dimensions[1],
                "predicted_count": len(selected),
                "ground_truth_count": len(gt_points) if gt_points is not None else "",
                "false_positive_count": fp if gt_points is not None else "",
                "false_negative_count": fn if gt_points is not None else "",
                "visual_evidence_category": "unclassified",
                "annotation_path": str(video_path),
            })
        processed += 1
        frame_index += 1
    capture.release()
    writer.release()
    return frame_results, prediction_rows


def write_threshold_report(path, model_label, threshold_rows, matching_radius, coordinate_metrics_available):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=[
            "model", "threshold", "mae", "rmse", "precision", "recall", "f1",
            "tp", "fp", "fn", "predicted_points", "matching_radius", "matching_protocol",
        ])
        writer.writeheader()
        for row in threshold_rows:
            writer.writerow({
                "model": model_label,
                "threshold": row["threshold"],
                "mae": "" if row["mae"] is None else "{:.6f}".format(row["mae"]),
                "rmse": "" if row["rmse"] is None else "{:.6f}".format(row["rmse"]),
                "precision": "{:.6f}".format(row["precision"]) if coordinate_metrics_available else "",
                "recall": "{:.6f}".format(row["recall"]) if coordinate_metrics_available else "",
                "f1": "{:.6f}".format(row["f1"]) if coordinate_metrics_available else "",
                "tp": row["tp"] if coordinate_metrics_available else "",
                "fp": row["fp"] if coordinate_metrics_available else "",
                "fn": row["fn"] if coordinate_metrics_available else "",
                "predicted_points": row["predicted_points"],
                "matching_radius": matching_radius,
                "matching_protocol": "Hungarian assignment when scipy is available; otherwise nearest-one-to-one greedy; predictions may match GT only within radius.",
            })


def main(argv=None):
    args = parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError("Input does not exist: {}".format(args.input))
    if args.max_long_edge < 128:
        raise ValueError("--max-long-edge must be at least 128.")
    if args.matching_radius <= 0 or not math.isfinite(args.matching_radius):
        raise ValueError("--matching-radius must be positive and finite.")
    if args.frame_skip < 1:
        raise ValueError("--frame-skip must be at least 1.")
    if args.max_frames < 0:
        raise ValueError("--max-frames cannot be negative.")
    if not args.thresholds or any(not math.isfinite(value) or not 0 <= value <= 1 for value in args.thresholds):
        raise ValueError("Thresholds must be finite values between 0 and 1.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ground_truth, has_point_gt = index_ground_truth(args.ground_truth)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = resolve_device(args.device)

    if args.input.is_dir():
        input_paths = sorted(
            path for path in args.input.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not input_paths:
            raise FileNotFoundError("No supported images found under {}".format(args.input))
    elif args.input.suffix.lower() in IMAGE_SUFFIXES:
        input_paths = [args.input]
    else:
        input_paths = None

    model_specs = [
        ("fine_tuned", args.checkpoint),
    ]
    if args.compare_checkpoint and args.compare_checkpoint.resolve() != args.checkpoint.resolve():
        model_specs.append(("pretrained", args.compare_checkpoint))

    all_prediction_rows = []
    all_threshold_rows = []
    comparison_rows = []
    for model_label, checkpoint in model_specs:
        model = load_model(checkpoint, device)
        if input_paths is not None:
            frame_results, prediction_rows = process_images(
                input_paths, model, device, args, ground_truth, has_point_gt,
                args.output_dir, model_label
            )
        else:
            frame_results, prediction_rows = process_video(
                args.input, model, device, args, ground_truth, has_point_gt,
                args.output_dir, model_label
            )
        threshold_rows = metrics_for_predictions(frame_results, sorted(set(args.thresholds)))
        all_prediction_rows.extend(prediction_rows)
        write_threshold_report(
            args.output_dir / "threshold_comparison_{}.csv".format(model_label),
            model_label,
            threshold_rows,
            args.matching_radius,
            has_point_gt,
        )
        all_threshold_rows.extend(
            {"model": model_label, **row} for row in threshold_rows
        )
        comparison_rows.append({"model": model_label, "checkpoint": str(checkpoint.resolve())})

    if all_prediction_rows:
        prediction_path = args.output_dir / "prediction_details.csv"
        fields = list(all_prediction_rows[0].keys())
        with prediction_path.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_prediction_rows)

    threshold_path = args.output_dir / "threshold_comparison.csv"
    if all_threshold_rows:
        fields = ["model", "threshold", "mae", "rmse", "precision", "recall", "f1", "tp", "fp", "fn", "predicted_points"]
        with threshold_path.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fields)
            writer.writeheader()
            for row in all_threshold_rows:
                output_row = {key: row[key] for key in fields}
                if not has_point_gt:
                    for key in ("precision", "recall", "f1", "tp", "fp", "fn"):
                        output_row[key] = ""
                writer.writerow(output_row)

    summary = {
        "input": str(args.input.resolve()),
        "models": comparison_rows,
        "matching_radius_pixels": args.matching_radius,
        "thresholds": sorted(set(args.thresholds)),
        "ground_truth_mode": "point_annotations" if has_point_gt else "count_only_or_unavailable",
        "diagnostic_protocol": "Softmax head-class probability; 1-to-1 spatial matching within documented radius.",
        "preprocessing": "RGB/BILINEAR resize to multiples of 128, ImageNet mean/std normalization; coordinates scaled back to original frame dimensions.",
        "false_positive_pattern_category": "unclassified; category assignment requires visual evidence",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# False-positive diagnostic summary",
        "",
        "## Protocol",
        "- Confidence = softmax probability for P2PNet class 1 (head).",
        "- Points are generated by regression offsets plus multi-level anchor points.",
        "- Confidence threshold comparison uses `{}`.".format(", ".join("{:.2f}".format(v) for v in sorted(set(args.thresholds)))),
        "- Matching radius: `{:.2f}` pixels in original image/frame coordinates.".format(args.matching_radius),
        "- One-to-one matching is Hungarian where SciPy is available; otherwise it uses deterministic nearest unmatched prediction/ground-truth greedy matching.",
        "- Low confidence is not itself false-positive evidence; FP status requires spatial mismatch against available ground truth.",
        "",
        "## Results",
    ]
    for row in all_threshold_rows:
        if row["mae"] is None:
            lines.append("- {} @ {:.2f}: count-only/GT metrics unavailable".format(row["model"], row["threshold"]))
        elif has_point_gt:
            lines.append(
                "- {} @ {:.2f}: MAE={:.3f}, RMSE={:.3f}, precision={:.3f}, recall={:.3f}, F1={:.3f}, TP={}, FP={}, FN={}".format(
                    row["model"], row["threshold"], row["mae"], row["rmse"],
                    row["precision"], row["recall"], row["f1"], row["tp"], row["fp"], row["fn"]
                )
            )
    lines.extend([
        "",
        "## False-positive pattern limitation",
        "No object categories were inferred automatically. Inspect `prediction_details.csv` and annotated outputs; assign categories only when the image/frame provides sufficient visual evidence.",
    ])
    (args.output_dir / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Diagnostic output: {}".format(args.output_dir))
    print("Threshold report: {}".format(threshold_path))
    print("Summary: {}".format(args.output_dir / "summary_report.md"))


if __name__ == "__main__":
    raise SystemExit(main())
