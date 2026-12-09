import sys
from pathlib import Path

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import predict_video
from inference.onnx_backend import OnnxRuntimeModel


class FixedSession:
    def __init__(self, logits, points):
        self.logits = logits
        self.points = points

    def run(self, _output_names, _inputs):
        return self.logits, self.points


def _fixed_backend():
    backend = object.__new__(OnnxRuntimeModel)
    backend.session = FixedSession(
        np.array([[[0.0, 2.0], [0.0, 1.0], [2.0, 0.0]]], dtype=np.float32),
        np.array([[[20.0, 20.0], [40.0, 40.0], [60.0, 60.0]]], dtype=np.float32),
    )
    backend.output_names = ["pred_logits", "pred_points"]
    backend.input_name = "images"
    backend.input_height = 64
    backend.input_width = 64
    backend.device = torch.device("cpu")
    return backend


def test_onnx_outputs_match_p2pnet_postprocessing_contract():
    backend = _fixed_backend()
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    points, _, _, _ = predict_video.prepare_and_infer(
        frame,
        backend,
        threshold=0.5,
        max_long_edge=1024,
    )

    np.testing.assert_allclose(points, [[20.0, 20.0], [40.0, 40.0]])


def test_onnx_backend_rejects_resolution_mismatch():
    backend = _fixed_backend()

    with pytest.raises(ValueError, match="expects input shape"):
        backend(torch.zeros((1, 3, 32, 64), dtype=torch.float32))


def test_backend_selection_keeps_pytorch_default_and_accepts_rtsp_onnx():
    assert predict_video.parse_args([]).backend == "pytorch"
    args = predict_video.parse_args(
        ["--mode", "rtsp", "--backend", "onnx", "--no-display"]
    )
    assert args.mode == "rtsp"
    assert args.backend == "onnx"


def test_onnx_backend_rejects_channels_last():
    with pytest.raises(SystemExit):
        predict_video.parse_args(
            ["--backend", "onnx", "--channels-last"]
        )
