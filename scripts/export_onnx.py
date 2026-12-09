"""Export an existing P2PNet checkpoint to a validated ONNX model."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))
DEFAULT_CHECKPOINT = (
    MODEL_ROOT / "outputs" / "finetuning_jhu" / "run02" / "checkpoints"
    / "best_mae.pth"
)
DEFAULT_OUTPUT = MODEL_ROOT / "outputs" / "onnx" / "p2pnet_best_mae.onnx"


class _P2PNetExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        outputs = self.model(images)
        return outputs["pred_logits"], outputs["pred_points"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Export the existing P2PNet checkpoint for ONNX Runtime CPU."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
        parser.error("--width and --height must be positive multiples of 32.")
    if args.threads < 1:
        parser.error("--threads must be at least 1.")
    if args.opset < 11:
        parser.error("--opset must be at least 11.")
    return args


def _validate_export(model, temporary_path, sample, checkpoint_hash, threads):
    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(temporary_path))
    onnx.checker.check_model(graph)
    metadata = {
        "architecture": "P2PNet",
        "checkpoint_sha256": checkpoint_hash,
        "input_height": str(sample.shape[2]),
        "input_width": str(sample.shape[3]),
    }
    existing_metadata = {item.key: item for item in graph.metadata_props}
    for key, value in metadata.items():
        if key in existing_metadata:
            existing_metadata[key].value = value
        else:
            item = graph.metadata_props.add()
            item.key = key
            item.value = value
    onnx.save(graph, str(temporary_path))

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(temporary_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    actual_logits, actual_points = session.run(
        ["pred_logits", "pred_points"],
        {input_name: sample.numpy()},
    )
    with torch.inference_mode():
        expected_logits, expected_points = _P2PNetExportWrapper(model)(sample)

    results = {}
    for name, expected, actual in (
        ("pred_logits", expected_logits.numpy(), actual_logits),
        ("pred_points", expected_points.numpy(), actual_points),
    ):
        difference = np.abs(expected - actual)
        results[name] = {
            "shape": list(expected.shape),
            "max_absolute_difference": float(difference.max(initial=0.0)),
            "mean_absolute_difference": float(difference.mean()),
        }
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"ONNX {name} differs from PyTorch.",
        )
    return results


def main(argv=None):
    args = parse_args(argv)
    checkpoint_path = args.checkpoint.resolve()
    output_path = args.output.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"P2PNet checkpoint does not exist: {checkpoint_path}")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite ONNX model '{output_path}'. Use --overwrite."
        )

    torch.set_num_threads(args.threads)
    from inference.onnx_backend import checkpoint_sha256
    from predict_video import load_model

    model = load_model(checkpoint_path, torch.device("cpu"))
    wrapper = _P2PNetExportWrapper(model).eval()
    sample = torch.zeros((1, 3, args.height, args.width), dtype=torch.float32)
    checkpoint_hash = checkpoint_sha256(checkpoint_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        prefix=output_path.stem + ".",
        suffix=".onnx",
        dir=str(output_path.parent),
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        torch.onnx.export(
            wrapper,
            sample,
            str(temporary_path),
            input_names=["images"],
            output_names=["pred_logits", "pred_points"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
        validation = _validate_export(
            model,
            temporary_path,
            sample,
            checkpoint_hash,
            args.threads,
        )
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite ONNX model '{output_path}'. Use --overwrite."
            )
        os.replace(str(temporary_path), str(output_path))
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"Exported ONNX model: {output_path}")
    print(f"Input shape: [1, 3, {args.height}, {args.width}] (NCHW)")
    print(f"ONNX opset: {args.opset}")
    print(f"Validated outputs: {validation}")
    print("Checkpoint was loaded read-only and was not modified.")


if __name__ == "__main__":
    main()
