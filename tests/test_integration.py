import json
import sys
import unittest
from pathlib import Path

import numpy as np
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import integration.inference_adapter as adapter


class IntegrationAdapterTests(unittest.TestCase):
    def tearDown(self):
        adapter.shutdown()

    def test_adapter_requires_initialization(self):
        result = adapter.predict_frame(np.zeros((24, 32, 3), dtype=np.uint8), "Camera A")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "ModelNotInitialized")
        json.dumps(result)

    def test_adapter_loads_default_yaml_configuration(self):
        with mock.patch.object(adapter, "P2PNetPredictor") as predictor:
            adapter.initialize_model()
            predictor.assert_called_once_with(
                checkpoint_path="release/weights/p2pnet_final.pth",
                device="auto",
                threshold=0.5,
                max_long_edge=1024,
                duplicate_suppression=False,
                duplicate_distance=8.0,
                cpu_threads=4,
            )

    def test_real_adapter_returns_serializable_structure(self):
        predictor = adapter.initialize_model({
            "checkpoint": PROJECT_ROOT / "release" / "weights" / "p2pnet_final.pth",
            "device": "cpu",
            "confidence_threshold": 0.5,
            "max_long_edge": 1024,
        })
        self.assertIsNotNone(predictor)
        result = adapter.predict_frame(
            np.zeros((240, 320, 3), dtype=np.uint8),
            "Camera A",
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["count"], len(result["detections"]))
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
