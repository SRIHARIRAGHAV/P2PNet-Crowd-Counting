"""Fine-tune the vendored P2PNet architecture on JHU-CROWD++ annotations.

This standalone training entry point is not used by dashboard inference.
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import build_model
from models.matcher import build_matcher_crowd
from models.p2pnet import SetCriterion_Crowd


EXPECTED_IMAGES = {"train": 2272, "val": 500, "test": 1600}
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _resolve_repository_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return path.resolve()


def _require_config_keys(value, expected_keys, section):
    if not isinstance(value, dict):
        raise ValueError("Configuration section '{}' must be a mapping.".format(section))
    missing = sorted(set(expected_keys) - set(value))
    unknown = sorted(set(value) - set(expected_keys))
    if missing or unknown:
        details = []
        if missing:
            details.append("missing required keys: {}".format(", ".join(missing)))
        if unknown:
            details.append("unknown keys: {}".format(", ".join(unknown)))
        raise ValueError(
            "Invalid configuration section '{}': {}.".format(
                section, "; ".join(details)
            )
        )
    return value


def _validate_yaml_config(config, path):
    sections = {
        "root": ("model", "dataset", "training", "validation", "output", "runtime"),
        "model": ("architecture", "pretrained_checkpoint"),
        "dataset": ("root", "annotation_policy"),
        "training": (
            "epochs",
            "batch_size",
            "workers",
            "optimizer",
            "learning_rate",
            "backbone_learning_rate",
            "device",
        ),
        "validation": ("tile_size", "overlap"),
        "output": ("directory",),
        "runtime": ("amp", "seed"),
    }
    config = _require_config_keys(config, sections["root"], "root")
    for section, keys in sections.items():
        if section != "root":
            _require_config_keys(config[section], keys, section)

    def require_string(section, key):
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                "Configuration value '{}.{}' must be a non-empty string.".format(
                    section, key
                )
            )
        return value

    if require_string("model", "architecture") != "P2PNet":
        raise ValueError("Configuration value 'model.architecture' must be 'P2PNet'.")
    require_string("model", "pretrained_checkpoint")
    require_string("dataset", "root")
    if config["dataset"]["annotation_policy"] not in (
        "exclude_out_of_bounds",
        "strict",
    ):
        raise ValueError(
            "Configuration value 'dataset.annotation_policy' must be "
            "'exclude_out_of_bounds' or 'strict'."
        )
    require_string("output", "directory")

    training = config["training"]
    for key in ("epochs", "batch_size"):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(
                "Configuration value 'training.{}' must be a positive integer."
                .format(key)
            )
    if type(training["workers"]) is not int or training["workers"] < 0:
        raise ValueError(
            "Configuration value 'training.workers' must be a non-negative integer."
        )
    if training["optimizer"] not in ("adam", "adamw"):
        raise ValueError(
            "Configuration value 'training.optimizer' must be 'adam' or 'adamw'."
        )
    for key in ("learning_rate", "backbone_learning_rate"):
        value = training[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(
                "Configuration value 'training.{}' must be a positive number."
                .format(key)
            )
    device = training["device"]
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Configuration value 'training.device' must be a string.")
    try:
        parsed_device = torch.device(device)
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            "Configuration value 'training.device' is not a valid PyTorch device."
        ) from error
    if parsed_device.type not in ("cpu", "cuda"):
        raise ValueError("Configuration value 'training.device' must be cpu or cuda.")

    validation = config["validation"]
    tile_size = validation["tile_size"]
    overlap = validation["overlap"]
    if type(tile_size) is not int or tile_size < 128 or tile_size % 128:
        raise ValueError(
            "Configuration value 'validation.tile_size' must be a positive "
            "multiple of 128, at least 128."
        )
    if (
        type(overlap) is not int
        or overlap < 0
        or overlap >= tile_size
        or overlap % 128
    ):
        raise ValueError(
            "Configuration value 'validation.overlap' must be a multiple of 128 "
            "smaller than tile_size."
        )

    runtime = config["runtime"]
    if type(runtime["amp"]) is not bool:
        raise ValueError("Configuration value 'runtime.amp' must be a boolean.")
    if type(runtime["seed"]) is not int or runtime["seed"] < 0:
        raise ValueError(
            "Configuration value 'runtime.seed' must be a non-negative integer."
        )
    return config


def _load_yaml_config(path):
    if not path.is_file():
        raise FileNotFoundError("Configuration file not found: {}".format(path))
    try:
        with path.open("r", encoding="utf-8") as source:
            config = yaml.safe_load(source)
    except yaml.YAMLError as error:
        raise ValueError("Invalid YAML in configuration {}: {}".format(path, error)) from error
    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML mapping: {}".format(path))
    return _validate_yaml_config(config, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Fine-tune original P2PNet on JHU-CROWD++."
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--dataset-root",
        type=Path,
    )
    parser.add_argument(
        "--pretrained",
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
    )
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-backbone", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--optimizer", choices=("adam", "adamw"))
    parser.add_argument("--lr-drop-epoch", type=int)
    parser.add_argument("--clip-max-norm", type=float)
    parser.add_argument("--crop-size", type=int)
    parser.add_argument("--val-tile-size", type=int)
    parser.add_argument("--val-overlap", type=int)
    parser.add_argument("--point-loss-coef", type=float)
    parser.add_argument("--eos-coef", type=float)
    parser.add_argument("--set-cost-class", type=float)
    parser.add_argument("--set-cost-point", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-split", choices=("val", "test"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--annotation-policy",
        choices=("exclude_out_of_bounds", "strict"),
    )
    cli_args = parser.parse_args(argv)
    config_path = (
        _resolve_repository_path(cli_args.config)
        if cli_args.config is not None
        else None
    )

    values = {
        "architecture": "P2PNet",
        "dataset_root": REPOSITORY_ROOT / "dataset" / "JHU-CROWD++",
        "pretrained": REPOSITORY_ROOT / "original_repo" / "weights" / "SHTechA.pth",
        "output_dir": REPOSITORY_ROOT / "outputs" / "finetuning_jhu" / "default",
        "device": "cuda",
        "epochs": 100,
        "batch_size": 8,
        "workers": 4,
        "lr": 1e-5,
        "lr_backbone": 1e-6,
        "weight_decay": 1e-4,
        "optimizer": "adam",
        "lr_drop_epoch": 80,
        "clip_max_norm": 0.1,
        "crop_size": 128,
        "val_tile_size": 1024,
        "val_overlap": 128,
        "point_loss_coef": 0.0002,
        "eos_coef": 0.5,
        "set_cost_class": 1.0,
        "set_cost_point": 0.05,
        "seed": 42,
        "annotation_policy": None,
        "amp": False,
    }
    if config_path is not None:
        config = _load_yaml_config(config_path)
        values.update(
            {
                "architecture": config["model"]["architecture"],
                "pretrained": config["model"]["pretrained_checkpoint"],
                "dataset_root": config["dataset"]["root"],
                "annotation_policy": config["dataset"]["annotation_policy"],
                "epochs": config["training"]["epochs"],
                "batch_size": config["training"]["batch_size"],
                "workers": config["training"]["workers"],
                "optimizer": config["training"]["optimizer"],
                "lr": config["training"]["learning_rate"],
                "lr_backbone": config["training"]["backbone_learning_rate"],
                "device": config["training"]["device"],
                "val_tile_size": config["validation"]["tile_size"],
                "val_overlap": config["validation"]["overlap"],
                "output_dir": config["output"]["directory"],
                "amp": config["runtime"]["amp"],
                "seed": config["runtime"]["seed"],
            }
        )

    for name in (
        "dataset_root",
        "pretrained",
        "output_dir",
        "device",
        "epochs",
        "batch_size",
        "workers",
        "lr",
        "lr_backbone",
        "weight_decay",
        "optimizer",
        "lr_drop_epoch",
        "clip_max_norm",
        "crop_size",
        "val_tile_size",
        "val_overlap",
        "point_loss_coef",
        "eos_coef",
        "set_cost_class",
        "set_cost_point",
        "seed",
        "amp",
        "annotation_policy",
    ):
        cli_value = getattr(cli_args, name, None)
        if cli_value is not None:
            values[name] = cli_value

    for name in ("dataset_root", "pretrained", "output_dir"):
        values[name] = _resolve_repository_path(values[name])
    resume = (
        _resolve_repository_path(cli_args.resume)
        if cli_args.resume is not None
        else None
    )
    return argparse.Namespace(
        **values,
        config=config_path,
        resume=resume,
        eval_only=cli_args.eval_only,
        eval_split=cli_args.eval_split or "test",
        smoke_test=cli_args.smoke_test,
    )


def _read_image_counts(path):
    if not path.is_file():
        raise FileNotFoundError("Missing image-level labels: {}".format(path))
    result = {}
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        for line_number, row in enumerate(csv.reader(source), 1):
            if not row:
                continue
            if len(row) != 5:
                raise ValueError(
                    "{} line {} must have five comma-separated fields.".format(
                        path, line_number
                    )
                )
            image_id = Path(row[0].strip()).stem
            try:
                count = int(row[1].strip())
            except ValueError as error:
                raise ValueError(
                    "{} line {} has an invalid image count.".format(
                        path, line_number
                    )
                ) from error
            if not image_id or count < 0:
                raise ValueError(
                    "{} line {} has an empty image id or negative count.".format(
                        path, line_number
                    )
                )
            if image_id in result:
                raise ValueError(
                    "{} contains duplicate image id {}.".format(path, image_id)
                )
            result[image_id] = count
    return result


def _point_in_bounds(x, y, image_width, image_height):
    return 0 <= x < image_width and 0 <= y < image_height


def _read_points(path, image_width, image_height):
    points = []
    retained_points = []
    out_of_bounds = []
    with path.open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 6:
                raise ValueError(
                    "{} line {} must contain x y w h occlusion blur.".format(
                        path, line_number
                    )
                )
            try:
                x, y = float(fields[0]), float(fields[1])
                float(fields[2])
                float(fields[3])
                int(fields[4])
                int(fields[5])
            except ValueError as error:
                raise ValueError(
                    "{} line {} contains invalid annotation values.".format(
                        path, line_number
                    )
                ) from error
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(
                    "{} line {} contains a non-finite point.".format(
                        path, line_number
                    )
                )
            point = (x, y)
            points.append(point)
            if not _point_in_bounds(x, y, image_width, image_height):
                out_of_bounds.append((line_number, x, y))
            else:
                retained_points.append(point)
    return (
        np.asarray(points, dtype=np.float32).reshape(-1, 2),
        np.asarray(retained_points, dtype=np.float32).reshape(-1, 2),
        out_of_bounds,
    )


class JHUCrowdDataset(Dataset):
    def __init__(
        self,
        dataset_root,
        split,
        training=False,
        crop_size=128,
        annotation_policy="strict",
        validate_official_count=True,
    ):
        if split not in EXPECTED_IMAGES:
            raise ValueError("Unsupported JHU split: {}".format(split))
        if annotation_policy not in ("exclude_out_of_bounds", "strict"):
            raise ValueError(
                "Unsupported annotation policy: {}".format(annotation_policy)
            )
        if split == "test" and annotation_policy != "strict":
            raise ValueError("Test annotations require the strict policy.")
        self.dataset_root = Path(dataset_root).resolve()
        self.split = split
        self.training = training
        self.crop_size = crop_size
        self.annotation_policy = annotation_policy
        split_root = self.dataset_root / split
        image_dir = split_root / "images"
        annotation_dir = split_root / "gt"
        if not image_dir.is_dir():
            raise FileNotFoundError("Missing JHU image directory: {}".format(image_dir))
        if not annotation_dir.is_dir():
            raise FileNotFoundError(
                "Missing JHU annotation directory: {}".format(annotation_dir)
            )

        image_by_id = {}
        for path in sorted(image_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                if path.stem in image_by_id:
                    raise ValueError(
                        "{} contains duplicate image id {}.".format(split, path.stem)
                    )
                image_by_id[path.stem] = path
        annotation_by_id = {}
        for path in sorted(annotation_dir.glob("*.txt")):
            if path.stem in annotation_by_id:
                raise ValueError(
                    "{} contains duplicate annotation id {}.".format(
                        split, path.stem
                    )
                )
            annotation_by_id[path.stem] = path
        image_counts = _read_image_counts(split_root / "image_labels.txt")

        for label, found, expected in (
            ("images", set(image_by_id), set(image_counts)),
            ("annotations", set(annotation_by_id), set(image_counts)),
        ):
            missing = sorted(expected - found)
            extra = sorted(found - expected)
            if missing or extra:
                raise ValueError(
                    "{} {} do not map one-to-one to image_labels.txt "
                    "(missing {}, extra {}).".format(
                        split, label, missing[:10], extra[:10]
                    )
                )
        if validate_official_count and len(image_counts) != EXPECTED_IMAGES[split]:
            raise ValueError(
                "{} has {} records; expected the official {}-image split.".format(
                    split, len(image_counts), EXPECTED_IMAGES[split]
                )
            )

        self.records = []
        self.empty_annotations = 0
        self.empty_after_filter = 0
        self.all_points_excluded_images = 0
        self.original_point_count = 0
        self.point_count = 0
        self.out_of_bounds = []
        self.excluded_points_per_image = {}
        for image_id in sorted(image_counts):
            image_path = image_by_id[image_id]
            annotation_path = annotation_by_id[image_id]
            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    width, height = image.size
            except (OSError, ValueError) as error:
                raise ValueError(
                    "Cannot read {}: {}".format(image_path, error)
                ) from error
            points, retained_points, invalid_points = _read_points(
                annotation_path, width, height
            )
            expected_count = image_counts[image_id]
            if len(points) != expected_count:
                raise ValueError(
                    "{} has {} point rows but image_labels.txt records {}.".format(
                        annotation_path, len(points), expected_count
                    )
                )
            if len(points) == 0:
                self.empty_annotations += 1
            excluded_count = len(invalid_points)
            self.excluded_points_per_image[image_id] = excluded_count
            self.original_point_count += len(points)
            self.point_count += len(retained_points)
            if len(retained_points) == 0:
                self.empty_after_filter += 1
                if len(points) > 0 and excluded_count == len(points):
                    self.all_points_excluded_images += 1
            self.out_of_bounds.extend(
                (str(annotation_path), line, x, y)
                for line, x, y in invalid_points
            )
            self.records.append(
                {
                    "image_path": image_path,
                    "annotation_path": annotation_path,
                    "image_id": image_id,
                    "count": len(retained_points),
                    "original_count": expected_count,
                    "width": width,
                    "height": height,
                    "points": (
                        retained_points
                        if annotation_policy == "exclude_out_of_bounds"
                        else points
                    ),
                }
            )

        print(
            "{}: {} images, {} retained / {} original points, {} empty annotations, "
            "{} empty after filtering, {} out-of-bounds points (policy={})."
            .format(
                split,
                len(self.records),
                self.point_count,
                self.original_point_count,
                self.empty_annotations,
                self.empty_after_filter,
                len(self.out_of_bounds),
                annotation_policy,
            )
        )
        if self.out_of_bounds and annotation_policy == "strict":
            examples = "; ".join(
                "{} line {}: ({}, {})".format(path, line, x, y)
                for path, line, x, y in self.out_of_bounds[:5]
            )
            message = (
                "{} has {} point coordinates outside image bounds. Original "
                "annotations were not changed. Examples: {}".format(
                    split, len(self.out_of_bounds), examples
                )
            )
            raise ValueError(message + ".")

    @property
    def annotation_statistics(self):
        return {
            "policy": self.annotation_policy,
            "images": len(self.records),
            "original_points": self.original_point_count,
            "retained_points": self.point_count,
            "excluded_points": len(self.out_of_bounds),
            "empty_annotation_images": self.empty_annotations,
            "empty_after_filter_images": self.empty_after_filter,
            "all_points_excluded_images": self.all_points_excluded_images,
            "excluded_points_per_image": dict(self.excluded_points_per_image),
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["image_path"]) as source:
            image = source.convert("RGB")
        points = record["points"].copy()

        if self.training:
            scale = random.uniform(0.7, 1.3)
            old_width, old_height = image.size
            new_width = max(1, int(round(old_width * scale)))
            new_height = max(1, int(round(old_height * scale)))
            image = image.resize(
                (new_width, new_height), Image.Resampling.BILINEAR
            )
            points[:, 0] *= new_width / old_width
            points[:, 1] *= new_height / old_height
            if new_width < self.crop_size or new_height < self.crop_size:
                padded = Image.new(
                    "RGB",
                    (max(new_width, self.crop_size), max(new_height, self.crop_size)),
                    (0, 0, 0),
                )
                padded.paste(image, (0, 0))
                image = padded
            left = random.randint(0, image.width - self.crop_size)
            top = random.randint(0, image.height - self.crop_size)
            image = image.crop(
                (left, top, left + self.crop_size, top + self.crop_size)
            )
            inside = (
                (points[:, 0] >= left)
                & (points[:, 0] < left + self.crop_size)
                & (points[:, 1] >= top)
                & (points[:, 1] < top + self.crop_size)
            )
            points = points[inside]
            points[:, 0] -= left
            points[:, 1] -= top
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                points[:, 0] = self.crop_size - 1 - points[:, 0]

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(image_array).permute(2, 0, 1).contiguous()
        tensor = (tensor - IMAGE_MEAN) / IMAGE_STD
        target = {
            "point": torch.from_numpy(points.copy()).to(dtype=torch.float32),
            "labels": torch.ones(len(points), dtype=torch.int64),
            "image_id": record["image_id"],
            "count": record["count"],
            "width": image.width if not self.training else self.crop_size,
            "height": image.height if not self.training else self.crop_size,
        }
        return tensor, target


def collate_train(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def collate_val(batch):
    if len(batch) != 1:
        raise ValueError("Validation uses batch size 1 to bound GPU memory.")
    return batch[0]


def _resolve_annotation_policy(split, requested_policy):
    if split == "test":
        if requested_policy not in (None, "strict"):
            raise ValueError(
                "Test evaluation is strict; exclude_out_of_bounds is not approved."
            )
        return "strict"
    return requested_policy or "exclude_out_of_bounds"


def load_pretrained_model(checkpoint_path, row=2, line=2):
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Pretrained checkpoint does not exist: {}".format(checkpoint_path)
        )
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except Exception as error:
        raise RuntimeError(
            "Could not safely load pretrained checkpoint {}: {}".format(
                checkpoint_path, error
            )
        ) from error
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(
            "Expected checkpoint dictionary containing a 'model' state dict: {}"
            .format(checkpoint_path)
        )
    state = checkpoint["model"]
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise TypeError("Checkpoint 'model' value is not a tensor state dictionary.")

    args = argparse.Namespace(backbone="vgg16_bn", row=row, line=line)
    model = build_model(args, training=False)
    model_state = model.state_dict()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        missing = sorted(set(model_state) - set(state))
        unexpected = sorted(set(state) - set(model_state))
        shape_mismatches = sorted(
            key
            for key in set(model_state) & set(state)
            if model_state[key].shape != state[key].shape
        )
        raise RuntimeError(
            "Strict pretrained loading failed. Missing keys: {}; unexpected "
            "keys: {}; shape mismatches: {}. Original error: {}".format(
                missing, unexpected, shape_mismatches, error
            )
        ) from error

    not_equal = [
        key
        for key, value in state.items()
        if not torch.equal(model.state_dict()[key], value)
    ]
    if not_equal:
        raise RuntimeError(
            "Pretrained tensors did not initialize exactly: {}".format(not_equal[:20])
        )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        "Loaded pretrained model strictly: {} state entries, {} parameters from {}."
        .format(len(state), parameter_count, checkpoint_path)
    )
    return model, parameter_count


def build_criterion(args):
    matcher = build_matcher_crowd(args)
    return SetCriterion_Crowd(
        num_classes=1,
        matcher=matcher,
        weight_dict={"loss_ce": 1.0, "loss_point": args.point_loss_coef},
        eos_coef=args.eos_coef,
        losses=["labels", "points"],
    )


def _load_training_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    expected_annotation_policy=None,
):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise RuntimeError("Could not load resume checkpoint {}.".format(path)) from error
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Resume checkpoint must contain a 'model' state dict.")
    try:
        model.load_state_dict(checkpoint["model"], strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "Strict resume checkpoint loading failed for {}: {}".format(path, error)
        ) from error
    if expected_annotation_policy is not None:
        saved_policy = checkpoint.get("annotation_policy")
        if saved_policy != expected_annotation_policy:
            raise ValueError(
                "Resume checkpoint annotation policy {} does not match current "
                "policy {}.".format(saved_policy, expected_annotation_policy)
            )
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    return checkpoint


def _save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _ensure_output_separate(output_dir, pretrained):
    output_dir = Path(output_dir).resolve()
    weights_dir = (REPOSITORY_ROOT / "original_repo" / "weights").resolve()
    try:
        output_dir.relative_to(weights_dir)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Training outputs must not be written under original_repo/weights."
        )
    if output_dir == Path(pretrained).resolve():
        raise ValueError("Output directory cannot be the pretrained checkpoint.")
    return output_dir


def _tile_origins(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    origins = list(range(0, length - tile_size + 1, stride))
    last = int(math.ceil((length - tile_size) / 128.0) * 128)
    if origins[-1] != last:
        origins.append(last)
    return origins


@torch.no_grad()
def count_image(
    model,
    image,
    width,
    height,
    device,
    tile_size,
    overlap,
    amp=False,
):
    y_origins = _tile_origins(height, tile_size, overlap)
    x_origins = _tile_origins(width, tile_size, overlap)
    count = 0
    for y_index, top in enumerate(y_origins):
        for x_index, left in enumerate(x_origins):
            tile = torch.zeros((3, tile_size, tile_size), dtype=image.dtype)
            source = image[:, top : top + tile_size, left : left + tile_size]
            tile[:, : source.shape[1], : source.shape[2]] = source
            tile = tile.unsqueeze(0).to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp,
            ):
                outputs = model(tile)
            scores = F.softmax(outputs["pred_logits"].float(), dim=-1)[0, :, 1]
            points = outputs["pred_points"].float()[0]
            accepted = scores > 0.5

            if x_index > 0:
                left_boundary = (x_origins[x_index - 1] + tile_size + left) / 2
                accepted &= points[:, 0] + left >= left_boundary
            if x_index + 1 < len(x_origins):
                right_boundary = (left + tile_size + x_origins[x_index + 1]) / 2
                accepted &= points[:, 0] + left < right_boundary
            else:
                accepted &= points[:, 0] + left < width
            if y_index > 0:
                top_boundary = (y_origins[y_index - 1] + tile_size + top) / 2
                accepted &= points[:, 1] + top >= top_boundary
            if y_index + 1 < len(y_origins):
                bottom_boundary = (top + tile_size + y_origins[y_index + 1]) / 2
                accepted &= points[:, 1] + top < bottom_boundary
            else:
                accepted &= points[:, 1] + top < height
            accepted &= points[:, 0] + left >= 0
            accepted &= points[:, 1] + top >= 0
            count += int(accepted.sum().item())
    return count


@torch.no_grad()
def evaluate(model, data_loader, device, args, max_batches=None):
    model.eval()
    absolute_errors = []
    squared_errors = []
    for batch_index, (image, target) in enumerate(data_loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        prediction = count_image(
            model,
            image,
            target["width"],
            target["height"],
            device,
            args.val_tile_size,
            args.val_overlap,
            args.amp,
        )
        error = prediction - target["count"]
        absolute_errors.append(abs(error))
        squared_errors.append(error * error)
    if not absolute_errors:
        raise RuntimeError("Validation/evaluation dataset produced no batches.")
    return (
        sum(absolute_errors) / len(absolute_errors),
        math.sqrt(sum(squared_errors) / len(squared_errors)),
        len(absolute_errors),
    )


def _validate_args(args):
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch-size must be positive; workers cannot be negative.")
    if args.crop_size < 128 or args.crop_size % 128:
        raise ValueError("--crop-size must be a positive multiple of 128, at least 128.")
    if args.val_tile_size < 128 or args.val_tile_size % 128:
        raise ValueError("--val-tile-size must be a positive multiple of 128.")
    if (
        args.val_overlap < 0
        or args.val_overlap >= args.val_tile_size
        or args.val_overlap % 128
    ):
        raise ValueError(
            "--val-overlap must be a multiple of 128, smaller than val-tile-size."
        )
    if args.lr <= 0 or args.lr_backbone <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rates must be positive and weight decay non-negative.")
    if args.amp and (not torch.cuda.is_available() or args.device == "cpu"):
        raise ValueError("--amp requires CUDA.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch build.")
    if args.smoke_test and args.eval_only:
        raise ValueError("--smoke-test and --eval-only cannot be combined.")


def _run_training(args):
    _validate_args(args)
    if args.eval_only:
        eval_policy = _resolve_annotation_policy(args.eval_split, args.annotation_policy)
    else:
        train_policy = _resolve_annotation_policy("train", args.annotation_policy)
        val_policy = _resolve_annotation_policy("val", args.annotation_policy)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    output_dir = _ensure_output_separate(args.output_dir, args.pretrained)
    if (
        not args.eval_only
        and args.resume is None
        and output_dir.is_dir()
        and any(output_dir.iterdir())
    ):
        raise FileExistsError(
            "Refusing to overwrite existing training outputs in {}. Choose a new "
            "--output-dir or pass --resume.".format(output_dir)
        )

    model, parameter_count = load_pretrained_model(args.pretrained)
    criterion = build_criterion(args)
    model.to(device)
    criterion.to(device)

    if args.eval_only:
        if args.resume is None:
            raise ValueError("--eval-only requires --resume with a trained checkpoint.")
        _load_training_checkpoint(args.resume, model)
        dataset = JHUCrowdDataset(
            args.dataset_root,
            args.eval_split,
            annotation_policy=eval_policy,
        )
        data_loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_val,
        )
        mae, rmse, count = evaluate(model, data_loader, device, args)
        result = {
            "checkpoint": str(Path(args.resume).resolve()),
            "split": args.eval_split,
            "images_evaluated": count,
            "out_of_bounds_points": len(dataset.out_of_bounds),
            "annotation_policy": dataset.annotation_policy,
            "annotation_statistics": dataset.annotation_statistics,
            "mae": mae,
            "rmse": rmse,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "evaluation_{}.json".format(args.eval_split)
        report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        annotation_report = {
            "dataset_root": str(dataset.dataset_root),
            "splits": {args.eval_split: dataset.annotation_statistics},
        }
        (output_dir / "annotation_report_{}.json".format(args.eval_split)).write_text(
            json.dumps(annotation_report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
        return

    train_dataset = JHUCrowdDataset(
        args.dataset_root,
        "train",
        training=True,
        crop_size=args.crop_size,
        annotation_policy=train_policy,
    )
    val_dataset = JHUCrowdDataset(
        args.dataset_root,
        "val",
        annotation_policy=val_policy,
    )
    annotation_policies = {
        "train": train_dataset.annotation_policy,
        "val": val_dataset.annotation_policy,
    }
    annotation_statistics = {
        "train": train_dataset.annotation_statistics,
        "val": val_dataset.annotation_statistics,
    }
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        collate_fn=collate_train,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        collate_fn=collate_val,
    )

    parameter_groups = [
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if "backbone" not in name
            ],
            "lr": args.lr,
        },
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if "backbone" in name
            ],
            "lr": args.lr_backbone,
        },
    ]
    optimizer_class = (
        torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    )
    optimizer = optimizer_class(
        parameter_groups, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_drop_epoch, gamma=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    start_epoch = 1
    best_mae = math.inf
    best_rmse = math.inf
    if args.resume is not None:
        checkpoint = _load_training_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            scaler,
            expected_annotation_policy=annotation_policies,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_mae = float(checkpoint.get("best_mae", math.inf))
        best_rmse = float(checkpoint.get("best_rmse", math.inf))

    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            "dataset_root": str(Path(args.dataset_root).resolve()),
            "pretrained": str(Path(args.pretrained).resolve()),
            "model_parameters": parameter_count,
            "training_images": len(train_dataset),
            "validation_images": len(val_dataset),
            "training_points": train_dataset.point_count,
            "validation_points": val_dataset.point_count,
            "training_out_of_bounds_points": len(train_dataset.out_of_bounds),
            "validation_out_of_bounds_points": len(val_dataset.out_of_bounds),
            "annotation_policy": annotation_policies,
            "annotation_statistics": annotation_statistics,
            "architecture": "original P2PNet, vgg16_bn, row=2, line=2",
            "pretrained_load": "strict=True; all state tensors verified equal",
            "training_image_policy": (
                "random 128x128 crops; native image pixel coordinates; "
                "0.7-1.3 scale jitter and horizontal flip"
            ),
            "validation_image_policy": (
                "native resolution, 1024x1024 overlapping tiles with "
                "128-pixel overlap; no resizing"
            ),
        }
    )
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    annotation_report = {
        "dataset_root": str(Path(args.dataset_root).resolve()),
        "splits": annotation_statistics,
    }
    (output_dir / "annotation_report.json").write_text(
        json.dumps(annotation_report, indent=2) + "\n", encoding="utf-8"
    )
    history_path = output_dir / "history.csv"
    if not history_path.exists() or start_epoch == 1:
        with history_path.open("w", newline="", encoding="utf-8") as history_file:
            writer = csv.writer(history_file)
            writer.writerow(
                [
                    "epoch",
                    "training_loss",
                    "training_loss_ce",
                    "training_loss_point",
                    "validation_mae",
                    "validation_rmse",
                    "lr",
                    "seconds",
                    "peak_cuda_allocated_mib",
                    "peak_cuda_reserved_mib",
                ]
            )

    if args.smoke_test:
        _run_smoke_test(
            args,
            model,
            criterion,
            optimizer,
            scheduler,
            scaler,
            train_loader,
            val_loader,
            device,
            output_dir,
            parameter_count,
            annotation_policies,
            annotation_statistics,
        )
        return

    checkpoint_dir = output_dir / "checkpoints"
    for epoch in range(start_epoch, args.epochs + 1):
        start_time = time.time()
        model.train()
        criterion.train()
        loss_totals = {"loss": 0.0, "loss_ce": 0.0, "loss_point": 0.0}
        batch_count = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = [
                {
                    key: value.to(device, non_blocking=True)
                    if isinstance(value, torch.Tensor)
                    else value
                    for key, value in target.items()
                }
                for target in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=args.amp,
            ):
                outputs = model(images)
                losses = criterion(outputs, targets)
                total_loss = sum(
                    losses[name] * criterion.weight_dict[name]
                    for name in losses
                    if name in criterion.weight_dict
                )
            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    "Non-finite training loss at epoch {} batch {}: {}".format(
                        epoch, batch_count, losses
                    )
                )
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            if args.clip_max_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.clip_max_norm
                )
            scaler.step(optimizer)
            scaler.update()
            loss_totals["loss"] += float(total_loss.detach().item())
            for name in ("loss_ce", "loss_point"):
                loss_totals[name] += float(losses[name].detach().item())
            batch_count += 1
        if batch_count == 0:
            raise RuntimeError("Training DataLoader produced no batches.")
        averages = {key: value / batch_count for key, value in loss_totals.items()}
        val_mae, val_rmse, val_count = evaluate(model, val_loader, device, args)
        if val_count != len(val_dataset):
            raise RuntimeError(
                "Validation evaluated {} of {} images.".format(
                    val_count, len(val_dataset)
                )
            )
        elapsed = time.time() - start_time
        scheduler.step()
        peak_allocated = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        peak_reserved = (
            torch.cuda.max_memory_reserved(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        row = [
            epoch,
            averages["loss"],
            averages["loss_ce"],
            averages["loss_point"],
            val_mae,
            val_rmse,
            optimizer.param_groups[0]["lr"],
            elapsed,
            peak_allocated,
            peak_reserved,
        ]
        with history_path.open("a", newline="", encoding="utf-8") as history_file:
            csv.writer(history_file).writerow(row)
        print(
            "epoch {}/{} loss={:.6f} val_mae={:.4f} val_rmse={:.4f} "
            "peak_cuda={:.1f} MiB".format(
                epoch,
                args.epochs,
                averages["loss"],
                val_mae,
                val_rmse,
                peak_allocated,
            )
        )

        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_mae": min(best_mae, val_mae),
            "best_rmse": min(best_rmse, val_rmse),
            "config": config,
            "annotation_policy": annotation_policies,
            "annotation_statistics": annotation_statistics,
        }
        _save_checkpoint(checkpoint_dir / "latest.pth", payload)
        if val_mae < best_mae:
            best_mae = val_mae
            payload["best_mae"] = best_mae
            _save_checkpoint(checkpoint_dir / "best_mae.pth", payload)
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            payload["best_rmse"] = best_rmse
            _save_checkpoint(checkpoint_dir / "best_rmse.pth", payload)


def _run_smoke_test(
    args,
    model,
    criterion,
    optimizer,
    scheduler,
    scaler,
    train_loader,
    val_loader,
    device,
    output_dir,
    parameter_count,
    annotation_policies,
    annotation_statistics,
):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    criterion.train()
    try:
        images, targets = next(iter(train_loader))
    except StopIteration as error:
        raise RuntimeError("Training DataLoader produced no batches.") from error
    images = images.to(device, non_blocking=True)
    targets = [
        {
            key: value.to(device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in target.items()
        }
        for target in targets
    ]
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=args.amp
    ):
        outputs = model(images)
        losses = criterion(outputs, targets)
        total_loss = sum(
            losses[name] * criterion.weight_dict[name]
            for name in losses
            if name in criterion.weight_dict
        )
    if not torch.isfinite(total_loss):
        raise RuntimeError("Smoke test produced a non-finite total loss.")
    if not all(torch.isfinite(loss).all().item() for loss in losses.values()):
        raise RuntimeError("Smoke test produced a non-finite component loss.")
    scaler.scale(total_loss).backward()
    scaler.unscale_(optimizer)
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    if not gradients:
        raise RuntimeError("Smoke test produced no model gradients.")
    if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
        raise RuntimeError("Smoke test produced non-finite gradients.")
    if args.clip_max_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max_norm)
    scaler.step(optimizer)
    scaler.update()
    changed = any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
        if name in before
    )
    if not changed:
        raise RuntimeError("Smoke test optimizer step did not update model parameters.")

    val_image, val_target = next(iter(val_loader))
    model.eval()
    predicted_count = count_image(
        model,
        val_image,
        val_target["width"],
        val_target["height"],
        device,
        args.val_tile_size,
        args.val_overlap,
        args.amp,
    )
    checkpoint_path = output_dir / "smoke_checkpoint.pth"
    if checkpoint_path.exists():
        raise FileExistsError(
            "Refusing to overwrite smoke checkpoint: {}".format(checkpoint_path)
        )
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": 0,
        "config": {
            "pretrained": str(Path(args.pretrained).resolve()),
            "dataset_root": str(Path(args.dataset_root).resolve()),
            "model_parameters": parameter_count,
            "smoke_test": True,
            "annotation_policy": annotation_policies,
            "annotation_statistics": annotation_statistics,
        },
        "annotation_policy": annotation_policies,
        "annotation_statistics": annotation_statistics,
    }
    _save_checkpoint(checkpoint_path, payload)
    allocated = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )
    reserved = (
        torch.cuda.max_memory_reserved(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )
    print(
        "Smoke test passed: loss={:.6f} loss_ce={:.6f} loss_point={:.6f}; "
        "validation count={} (ground truth={}); parameters updated; "
        "pretrained initialization verified; peak CUDA allocated={:.1f} MiB, "
        "reserved={:.1f} MiB; checkpoint={}".format(
            float(total_loss.detach().item()),
            float(losses["loss_ce"].detach().item()),
            float(losses["loss_point"].detach().item()),
            predicted_count,
            val_target["count"],
            allocated,
            reserved,
            checkpoint_path,
        )
    )


def main():
    args = parse_args()
    _run_training(args)


if __name__ == "__main__":
    main()
