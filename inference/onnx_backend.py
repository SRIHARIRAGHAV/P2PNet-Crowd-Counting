"""ONNX Runtime CPU inference for fixed-resolution P2PNet exports."""

import hashlib
from pathlib import Path

import numpy as np
import torch


def checkpoint_sha256(checkpoint_path):
    digest = hashlib.sha256()
    with Path(checkpoint_path).open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OnnxRuntimeModel:
    def __init__(self, model_path, checkpoint_path, threads=2):
        if threads < 0:
            raise ValueError("ONNX Runtime CPU thread count cannot be negative.")
        threads = threads or torch.get_num_threads()

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model does not exist: {model_path}")

        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "ONNX Runtime is optional. Install it with "
                "'pip install -r requirements-onnx.txt'."
            ) from error

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if "CPUExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("ONNX Runtime did not initialize CPUExecutionProvider.")

        inputs = self.session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise RuntimeError(
                "Expected a single NCHW image input in the exported ONNX model."
            )
        input_shape = inputs[0].shape
        if input_shape[0] != 1 or input_shape[1] != 3:
            raise RuntimeError(
                f"Expected an ONNX input with shape [1, 3, H, W], got {input_shape}."
            )
        if not isinstance(input_shape[2], int) or not isinstance(input_shape[3], int):
            raise RuntimeError(
                "The ONNX model must have fixed input height and width; "
                "export it for the configured inference resolution."
            )
        self.input_height = input_shape[2]
        self.input_width = input_shape[3]
        self.input_name = inputs[0].name

        output_names = {output.name for output in self.session.get_outputs()}
        expected_outputs = {"pred_logits", "pred_points"}
        if output_names != expected_outputs:
            raise RuntimeError(
                "Expected ONNX outputs pred_logits and pred_points, got "
                + ", ".join(sorted(output_names))
                + "."
            )
        self.output_names = ["pred_logits", "pred_points"]

        metadata = self.session.get_modelmeta().custom_metadata_map
        expected_hash = metadata.get("checkpoint_sha256")
        if not expected_hash:
            raise RuntimeError(
                "The ONNX model has no checkpoint fingerprint; export it with "
                "scripts/export_onnx.py."
            )
        actual_hash = checkpoint_sha256(checkpoint_path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                "The ONNX model was exported from a different checkpoint than "
                f"'{checkpoint_path}'."
            )
        self.device = torch.device("cpu")

    def __call__(self, samples):
        if isinstance(samples, torch.Tensor):
            if samples.device.type != "cpu":
                raise ValueError("ONNX Runtime CPU inference requires CPU tensors.")
            if samples.dtype != torch.float32:
                raise ValueError("ONNX Runtime input tensors must use float32.")
            samples = samples.detach().contiguous().numpy()
        else:
            samples = np.asarray(samples)

        expected_shape = (1, 3, self.input_height, self.input_width)
        if samples.shape != expected_shape:
            raise ValueError(
                f"ONNX model expects input shape {expected_shape}, "
                f"received {samples.shape}."
            )
        if samples.dtype != np.float32:
            raise ValueError("ONNX Runtime input arrays must use float32.")

        logits, points = self.session.run(
            self.output_names,
            {self.input_name: samples},
        )
        logits = np.asarray(logits, dtype=np.float32)
        points = np.asarray(points, dtype=np.float32)
        if (
            logits.ndim != 3
            or logits.shape[0] != 1
            or logits.shape[2] != 2
            or points.shape != (1, logits.shape[1], 2)
        ):
            raise RuntimeError(
                "ONNX model returned incompatible P2PNet output shapes: "
                f"pred_logits={logits.shape}, pred_points={points.shape}."
            )
        return {
            "pred_logits": torch.from_numpy(np.ascontiguousarray(logits)),
            "pred_points": torch.from_numpy(np.ascontiguousarray(points)),
        }
