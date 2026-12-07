This guide covers preparing JHU-CROWD++ annotations and fine-tuning P2PNet.
It documents the repository's existing dataset and checkpoint workflow.

# Fine-tuning original P2PNet on JHU-CROWD++

The fine-tuning command in `original_repo/finetune_jhu.py` uses the original
P2PNet model, Hungarian matcher, and classification/point losses. It loads
`original_repo/weights/SHTechA.pth` strictly and leaves that checkpoint
unchanged. Outputs default to `outputs/finetuning_jhu/default/`.

## Dataset compatibility and integrity

The expected, official dataset layout is:

```text
dataset/JHU-CROWD++/
  train/images/       2,272 images
  train/gt/           2,272 matching point files
  train/image_labels.txt
  val/images/           500 images
  val/gt/               500 matching point files
  val/image_labels.txt
  test/images/        1,600 images
  test/gt/            1,600 matching point files
  test/image_labels.txt
```

JHU point rows contain `x y w h occlusion blur`; P2PNet trains on the first
two values only. Image labels contain the official per-image count and are
checked against the annotation row count. The loader verifies image/annotation
IDs, image readability, split sizes, empty labels, finite points, and point
bounds. The loader applies `0 <= x < image_width` and
`0 <= y < image_height` identically to every annotation.

The audited dataset is available at
`/home/prodisyn_innovations/hari/P2PNet-Selected-Model/dataset/JHU-CROWD++/`.
It contains 2,272 train, 500 validation, and 1,600 test images, with matching
six-column GT files. The audit found 255 train, 74 validation, and 161 test
out-of-bounds points. Training and validation default to
`--annotation-policy exclude_out_of_bounds`: each invalid point is excluded,
valid points are retained, and no image is dropped. Empty annotation files
and images whose points are all excluded remain samples. Validation MAE/RMSE
use the retained-point count for each image. The source annotation files are
never changed.

The original strict behavior remains available with
`--annotation-policy strict` for train/validation. Test evaluation is always
strict: it fails on out-of-bounds test points, and the exclusion policy cannot
be selected for test until a separate test policy is approved. The current
test split therefore cannot yet be evaluated strictly. Training does not load
or use the test split.

`config.json` records the effective per-split policy and summary statistics.
`annotation_report.json` includes per-image exclusion counts for train and
validation; each training checkpoint also stores the effective policy and
statistics. Evaluation writes `annotation_report_<split>.json`.

JHU-CROWD++ is restricted to academic and non-commercial use; see its included
`dataset/JHU-CROWD++/License`.

## YAML configuration

The complete default run configuration is
[`configs/finetune_jhu.yaml`](../configs/finetune_jhu.yaml). All listed keys
are required and validated; unknown keys, invalid types, unsupported values,
and invalid tile sizes are reported before training starts.

| YAML key | Meaning |
| --- | --- |
| `model.architecture` | Fixed supported architecture; must be `P2PNet`. |
| `model.pretrained_checkpoint` | Checkpoint path, resolved from the repository root when relative. |
| `dataset.root` | JHU dataset root; absolute paths are accepted. |
| `dataset.annotation_policy` | `exclude_out_of_bounds` for train/validation, or `strict`; test always remains strict. |
| `training.epochs` | Number of epochs. |
| `training.batch_size` | Training batch size. |
| `training.workers` | DataLoader workers. |
| `training.optimizer` | `adam` or `adamw`. |
| `training.learning_rate` | Learning rate for non-backbone parameters. |
| `training.backbone_learning_rate` | Backbone learning rate. |
| `training.device` | `cuda` (including an optional device index) or `cpu`. |
| `validation.tile_size` | Validation/evaluation tile size; a multiple of 128. |
| `validation.overlap` | Tile overlap; a multiple of 128 and less than tile size. |
| `output.directory` | Run output directory, resolved from repository root when relative. |
| `runtime.amp` | Enables CUDA automatic mixed precision; false keeps the existing default. |
| `runtime.seed` | Seed applied to Python, NumPy, and PyTorch. |

Other supported options retain their existing defaults when omitted from YAML,
including weight decay, scheduler drop epoch, crop size, clipping, and loss
coefficients. Pass their existing CLI flags to override them for one run.
For example, `--batch-size 4 --lr 0.000005 --no-amp` overrides only those
three configured values; all other YAML values remain in effect. Existing
flags such as `--resume`, `--eval-only`, and `--smoke-test` remain available.
PyYAML is declared in the root requirements and used with `safe_load`.
The configured output is `outputs/finetuning_jhu/run02`; the existing `run01`
directory is not used or overwritten.

## Model, loss, optimizer, and image policy

The architecture is the exact upstream `vgg16_bn` P2PNet with 2x2 anchors,
the original FPN, classification and point-regression heads, and 21,579,344
parameters. The loader deserializes `checkpoint["model"]` safely, constructs
the model without downloading ImageNet weights, then uses `strict=True` and
verifies every loaded state tensor equals the checkpoint value.

Training calls the upstream `SetCriterion_Crowd` and Hungarian matcher. The
default optimizer is Adam, matching upstream. Initial learning rates are
`1e-5` for the heads and `1e-6` for the backbone, a conservative tenfold
reduction from the upstream `1e-4`/`1e-5` rates for full-model transfer
fine-tuning. Weight decay is `1e-4`; the default run is 100 epochs with a
StepLR drop after epoch 80. `--optimizer adamw` is available but Adam is the
compatibility default. The backbone is not frozen.

Training uses random 128x128 crops, 0.7-1.3 scale jitter, and horizontal
flips, following the upstream trainer's 128-pixel crop convention. Validation
and test use native-resolution image pixels split into 1024x1024 tiles with
128-pixel overlap; no image resizing or architecture changes are made. Tile
predictions are assigned to non-overlapping center regions to avoid
double-counting. Tiling limits GPU memory but provides less context than
whole-image inference near tile boundaries. Tile size and overlap are
configurable in multiples of 128.

The default batch size is 8, workers 4, and mixed precision is off. At
128x128 training crop size, this is the conservative initial configuration
for an 8 GiB GPU; each validation image is evaluated one at a time in tiles.
The script records peak CUDA allocated and reserved memory after each epoch.
Enable `--amp` only after a successful non-AMP smoke test.

On the RTX 5060 in this workspace (7.52 GiB reported by CUDA, PyTorch
2.7.1+cu128), a synthetic batch-8 128x128 forward/backward/Adam update used
503 MiB peak allocated / 638 MiB reserved. One synthetic native-resolution
1024x1024 validation tile used 1,119 MiB allocated / 1,132 MiB reserved.
These are measured single-step/tile values, not a full-dataset run or a
guarantee for other PyTorch/CUDA versions. An optional synthetic FP16 update
also had finite losses and gradients (370 MiB peak allocated), but AMP remains
off by default until the real-data smoke test has run.

## Commands

Run these commands from the repository root with an environment containing
PyTorch, torchvision, Pillow, NumPy, SciPy, and PyYAML. Configuration paths
are resolved from the repository root, not from the shell's working
directory. Values supplied on the command line override YAML only when the
corresponding option is present.

```bash
# Required before a full run. CLI values override YAML for this smoke run.
.venv-py310/bin/python -u original_repo/finetune_jhu.py \
  --config configs/finetune_jhu.yaml \
  --smoke-test \
  --output-dir outputs/finetuning_jhu/smoke \
  --batch-size 1 --workers 0

# Full pretrained fine-tuning (the requested final command).
.venv-py310/bin/python -u original_repo/finetune_jhu.py \
  --config configs/finetune_jhu.yaml

# Resume; optimizer, scheduler, and annotation policy must match the checkpoint.
.venv-py310/bin/python -u original_repo/finetune_jhu.py \
  --config configs/finetune_jhu.yaml \
  --resume outputs/finetuning_jhu/run02/checkpoints/latest.pth

# Evaluate on validation with the retained-point policy.
.venv-py310/bin/python -u original_repo/finetune_jhu.py \
  --config configs/finetune_jhu.yaml \
  --resume outputs/finetuning_jhu/run02/checkpoints/best_mae.pth \
  --eval-only --eval-split val
```

Validation MAE and RMSE are computed after every epoch from per-image
retained-point counts:
`MAE = mean(abs(predicted - ground_truth))` and
`RMSE = sqrt(mean((predicted - ground_truth)^2))`. The run writes `config.json`,
`annotation_report.json`, `history.csv`, `checkpoints/latest.pth`,
`checkpoints/best_mae.pth`, and `checkpoints/best_rmse.pth`. Checkpoints store
the annotation policy and per-split exclusion statistics. The smoke checkpoint
is separate and refuses to overwrite an existing smoke result. Full training
is not started by the smoke-test command.

The evaluation command writes `evaluation_val.json` and
`annotation_report_val.json` in the configured output directory. Test
evaluation remains strict and will reject the currently audited out-of-bounds
test points until a separate test annotation policy is approved.

The expected run layout is:

```text
outputs/finetuning_jhu/run02/
  config.json
  annotation_report.json
  history.csv
  checkpoints/
    latest.pth
    best_mae.pth
    best_rmse.pth
  evaluation_val.json             # eval-only, when requested
  annotation_report_val.json      # eval-only, when requested
  smoke_checkpoint.pth            # smoke test only
```
