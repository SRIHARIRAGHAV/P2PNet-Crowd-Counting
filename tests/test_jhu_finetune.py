"""Tests for local JHU-CROWD++ preparation and fine-tuning helpers."""

import copy
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "original_repo"))

from finetune_jhu import (  # noqa: E402
    JHUCrowdDataset,
    _resolve_annotation_policy,
    collate_val,
    evaluate,
    parse_args,
)

VALID_CONFIG = {
    "model": {
        "architecture": "P2PNet",
        "pretrained_checkpoint": "original_repo/weights/SHTechA.pth",
    },
    "dataset": {
        "root": "/home/prodisyn_innovations/hari/P2PNet-Selected-Model/dataset/JHU-CROWD++",
        "annotation_policy": "exclude_out_of_bounds",
    },
    "training": {
        "epochs": 100,
        "batch_size": 8,
        "workers": 4,
        "optimizer": "adam",
        "learning_rate": 0.00001,
        "backbone_learning_rate": 0.000001,
        "device": "cuda",
    },
    "validation": {"tile_size": 1024, "overlap": 128},
    "output": {"directory": "outputs/finetuning_jhu/run02"},
    "runtime": {"amp": False, "seed": 42},
}


class JHUCrowdDatasetTests(unittest.TestCase):
    def _create_split(self, root, split, samples, size=(192, 160)):
        split_root = root / split
        image_dir = split_root / "images"
        annotation_dir = split_root / "gt"
        image_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        with (split_root / "image_labels.txt").open(
            "w", newline="", encoding="utf-8"
        ) as destination:
            writer = csv.writer(destination)
            for image_id, rows, official_count, color in samples:
                Image.new("RGB", size, color=(color, color, color)).save(
                    image_dir / (image_id + ".jpg")
                )
                (annotation_dir / (image_id + ".txt")).write_text(
                    rows, encoding="utf-8"
                )
                writer.writerow(
                    [image_id + ".jpg", official_count, "scene", 0, 0]
                )

    def test_filter_keeps_valid_points_and_reports_exclusions_per_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = (
                "0 0 4 4 1 0\n"
                "191 159 4 4 1 0\n"
                "192 40 4 4 1 0\n"
            )
            self._create_split(root, "train", [("0001", rows, 3, 100)])
            dataset = JHUCrowdDataset(
                root,
                "train",
                annotation_policy="exclude_out_of_bounds",
                validate_official_count=False,
            )
            _, target = dataset[0]

            self.assertEqual(len(dataset), 1)
            self.assertEqual(target["count"], 2)
            self.assertEqual(
                target["point"].tolist(), [[0.0, 0.0], [191.0, 159.0]]
            )
            self.assertEqual(dataset.original_point_count, 3)
            self.assertEqual(dataset.point_count, 2)
            self.assertEqual(dataset.annotation_statistics["excluded_points"], 1)
            self.assertEqual(
                dataset.annotation_statistics["excluded_points_per_image"],
                {"0001": 1},
            )
            self.assertEqual(
                (root / "train" / "gt" / "0001.txt").read_text(
                    encoding="utf-8"
                ),
                rows,
            )

    def test_empty_annotation_is_retained_and_loads_as_empty_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._create_split(root, "train", [("0001", "", 0, 100)])
            dataset = JHUCrowdDataset(
                root,
                "train",
                training=True,
                annotation_policy="exclude_out_of_bounds",
                validate_official_count=False,
            )
            _, target = dataset[0]
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.empty_annotations, 1)
            self.assertEqual(tuple(target["point"].shape), (0, 2))
            self.assertEqual(tuple(target["labels"].shape), (0,))
            self.assertEqual(target["count"], 0)

    def test_image_with_only_out_of_bounds_points_is_kept_with_zero_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._create_split(
                root, "train", [("0001", "-1 40 4 4 1 0\n", 1, 100)]
            )
            dataset = JHUCrowdDataset(
                root,
                "train",
                annotation_policy="exclude_out_of_bounds",
                validate_official_count=False,
            )
            _, target = dataset[0]

            self.assertEqual(len(dataset), 1)
            self.assertEqual(target["count"], 0)
            self.assertEqual(tuple(target["point"].shape), (0, 2))
            self.assertEqual(dataset.all_points_excluded_images, 1)
            self.assertEqual(dataset.annotation_statistics["excluded_points"], 1)

    def test_validation_metrics_use_filtered_ground_truth_counts(self):
        class FilterAwareCountModel(torch.nn.Module):
            def forward(self, images):
                foreground = images[:, 0, 0, 0] > 0
                logits = torch.zeros(
                    (len(images), 2, 2), dtype=images.dtype, device=images.device
                )
                logits[:, :, 1] = -10
                logits[foreground, 0, 1] = 10
                points = torch.tensor(
                    [[[20.0, 20.0], [60.0, 60.0]]],
                    dtype=images.dtype,
                    device=images.device,
                ).repeat(len(images), 1, 1)
                return {"pred_logits": logits, "pred_points": points}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._create_split(
                root,
                "val",
                [
                    ("0001", "30 40 4 4 1 0\n192 40 4 4 1 0\n", 2, 255),
                    ("0002", "", 0, 0),
                ],
                size=(128, 128),
            )
            dataset = JHUCrowdDataset(
                root,
                "val",
                annotation_policy="exclude_out_of_bounds",
                validate_official_count=False,
            )
            data_loader = DataLoader(
                dataset, batch_size=1, collate_fn=collate_val
            )
            args = type(
                "Args",
                (),
                {"val_tile_size": 128, "val_overlap": 0, "amp": False},
            )()
            mae, rmse, count = evaluate(
                FilterAwareCountModel(),
                data_loader,
                torch.device("cpu"),
                args,
            )

            retained_counts = [dataset[index][1]["count"] for index in range(len(dataset))]

        self.assertEqual(retained_counts, [1, 0])
        self.assertEqual(dataset.point_count, 1)
        self.assertEqual(dataset.annotation_statistics["excluded_points"], 1)
        self.assertEqual(count, 2)
        self.assertEqual(mae, 0)
        self.assertEqual(rmse, 0)

    def test_strict_policy_rejects_out_of_bounds_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._create_split(
                root, "train", [("0001", "192 40 4 4 1 0\n", 1, 100)]
            )
            with self.assertRaisesRegex(ValueError, "outside image bounds"):
                JHUCrowdDataset(
                    root,
                    "train",
                    annotation_policy="strict",
                    validate_official_count=False,
                )

    def test_test_split_is_strict_by_default_and_cannot_exclude_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._create_split(
                root, "test", [("0001", "192 40 4 4 1 0\n", 1, 100)]
            )
            with self.assertRaisesRegex(ValueError, "outside image bounds"):
                JHUCrowdDataset(
                    root, "test", validate_official_count=False
                )
            with self.assertRaisesRegex(ValueError, "require the strict policy"):
                JHUCrowdDataset(
                    root,
                    "test",
                    annotation_policy="exclude_out_of_bounds",
                    validate_official_count=False,
                )

    def test_test_policy_resolution_rejects_exclusion(self):
        self.assertEqual(_resolve_annotation_policy("test", None), "strict")
        self.assertEqual(_resolve_annotation_policy("val", None), "exclude_out_of_bounds")
        with self.assertRaisesRegex(ValueError, "Test evaluation is strict"):
            _resolve_annotation_policy("test", "exclude_out_of_bounds")


class FineTuneConfigTests(unittest.TestCase):
    def _write_config(self, directory, config=None):
        path = Path(directory) / "finetune.yaml"
        path.write_text(
            yaml.safe_dump(
                VALID_CONFIG if config is None else config,
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return path

    def test_repository_yaml_loads_with_expected_values(self):
        config_path = REPOSITORY_ROOT / "configs" / "finetune_jhu.yaml"
        args = parse_args(["--config", str(config_path)])

        self.assertEqual(args.architecture, "P2PNet")
        self.assertEqual(
            args.pretrained,
            REPOSITORY_ROOT / "original_repo" / "weights" / "SHTechA.pth",
        )
        self.assertEqual(
            args.dataset_root,
            Path(
                "/home/prodisyn_innovations/hari/P2PNet-Selected-Model/"
                "dataset/JHU-CROWD++"
            ),
        )
        self.assertEqual(args.annotation_policy, "exclude_out_of_bounds")
        self.assertEqual(args.epochs, 100)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.workers, 4)
        self.assertEqual(args.optimizer, "adam")
        self.assertEqual(args.lr, 0.00001)
        self.assertEqual(args.lr_backbone, 0.000001)
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.val_tile_size, 1024)
        self.assertEqual(args.val_overlap, 128)
        self.assertEqual(
            args.output_dir,
            REPOSITORY_ROOT / "outputs" / "finetuning_jhu" / "run02",
        )
        self.assertFalse(args.amp)
        self.assertEqual(args.seed, 42)

    def test_missing_yaml_file_has_clear_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing.yaml"
            with self.assertRaisesRegex(
                FileNotFoundError, "Configuration file not found"
            ):
                parse_args(["--config", str(missing)])

    def test_missing_required_yaml_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = copy.deepcopy(VALID_CONFIG)
            del config["training"]["workers"]
            path = self._write_config(temporary, config)
            with self.assertRaisesRegex(
                ValueError, "training.*missing required keys: workers"
            ):
                parse_args(["--config", str(path)])

    def test_invalid_yaml_types_and_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            wrong_type = copy.deepcopy(VALID_CONFIG)
            wrong_type["training"]["epochs"] = "100"
            path = self._write_config(temporary, wrong_type)
            with self.assertRaisesRegex(ValueError, "training.epochs"):
                parse_args(["--config", str(path)])

            invalid_value = copy.deepcopy(VALID_CONFIG)
            invalid_value["validation"]["overlap"] = 1024
            path = self._write_config(temporary, invalid_value)
            with self.assertRaisesRegex(ValueError, "validation.overlap"):
                parse_args(["--config", str(path)])

    def test_relative_paths_resolve_from_repository_root_not_cwd(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = copy.deepcopy(VALID_CONFIG)
            config["model"]["pretrained_checkpoint"] = "weights/custom.pth"
            config["dataset"]["root"] = "data/jhu"
            config["output"]["directory"] = "outputs/custom"
            path = self._write_config(temporary, config)
            original_cwd = Path.cwd()
            try:
                os.chdir(temporary)
                args = parse_args(["--config", str(path)])
            finally:
                os.chdir(original_cwd)

        self.assertEqual(args.pretrained, REPOSITORY_ROOT / "weights" / "custom.pth")
        self.assertEqual(args.dataset_root, REPOSITORY_ROOT / "data" / "jhu")
        self.assertEqual(args.output_dir, REPOSITORY_ROOT / "outputs" / "custom")

    def test_explicit_cli_overrides_yaml_but_leaves_other_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = copy.deepcopy(VALID_CONFIG)
            config["runtime"]["amp"] = True
            path = self._write_config(temporary, config)
            args = parse_args(
                [
                    "--config",
                    str(path),
                    "--epochs",
                    "5",
                    "--workers",
                    "2",
                    "--no-amp",
                    "--output-dir",
                    "outputs/override",
                ]
            )

        self.assertEqual(args.epochs, 5)
        self.assertEqual(args.workers, 2)
        self.assertFalse(args.amp)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.output_dir, REPOSITORY_ROOT / "outputs" / "override")

    def test_existing_cli_overrides_work_without_yaml(self):
        args = parse_args(
            [
                "--epochs",
                "3",
                "--dataset-root",
                "dataset/other",
                "--amp",
                "--annotation-policy",
                "strict",
            ]
        )
        self.assertEqual(args.epochs, 3)
        self.assertEqual(args.dataset_root, REPOSITORY_ROOT / "dataset" / "other")
        self.assertTrue(args.amp)
        self.assertEqual(args.annotation_policy, "strict")

    def test_smoke_resume_and_evaluation_flags_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write_config(temporary)
            smoke_args = parse_args(["--config", str(path), "--smoke-test"])
            eval_args = parse_args(
                [
                    "--config",
                    str(path),
                    "--resume",
                    "outputs/finetuning_jhu/run02/checkpoints/latest.pth",
                    "--eval-only",
                    "--eval-split",
                    "val",
                ]
            )

        self.assertTrue(smoke_args.smoke_test)
        self.assertFalse(smoke_args.eval_only)
        self.assertTrue(eval_args.eval_only)
        self.assertEqual(eval_args.eval_split, "val")
        self.assertEqual(
            eval_args.resume,
            REPOSITORY_ROOT
            / "outputs"
            / "finetuning_jhu"
            / "run02"
            / "checkpoints"
            / "latest.pth",
        )


if __name__ == "__main__":
    unittest.main()
