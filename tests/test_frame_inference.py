import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from inference.predictor import P2PNetPredictor


class InferenceTests(unittest.TestCase):
    def test_invalid_inputs_are_controlled_results(self):
        predictor = P2PNetPredictor.__new__(P2PNetPredictor)
        predictor.threshold = 0.5
        predictor.max_long_edge = 1024
        predictor.duplicate_suppression = False
        predictor.duplicate_distance = 8.0
        predictor.device = __import__("torch").device("cpu")
        predictor.model = None

        none_result = predictor.predict_frame(None, "Camera A")
        empty_result = predictor.predict_frame(
            np.zeros((0, 12, 3), dtype=np.uint8),
            "Camera A",
        )
        shape_result = predictor.predict_frame(
            np.zeros((12, 12), dtype=np.uint8),
            "Camera A",
        )
        self.assertEqual(none_result["status"], "error")
        self.assertEqual(empty_result["status"], "error")
        self.assertEqual(shape_result["status"], "error")
        self.assertEqual(none_result["camera_id"], "Camera A")

    def test_real_frame_inference(self):
        predictor = P2PNetPredictor(
            PROJECT_ROOT / "release" / "weights" / "p2pnet_final.pth",
            "cpu",
            threshold=0.5,
        )
        try:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            result = predictor.predict_frame(frame, "Camera A")
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["count"], len(result["detections"]))
            self.assertEqual(result["camera_id"], "Camera A")
            for detection in result["detections"]:
                self.assertTrue(0 <= detection["score"] <= 1)
                self.assertTrue(0 <= detection["x"] < 320)
                self.assertTrue(0 <= detection["y"] < 240)
        finally:
            predictor.shutdown()


if __name__ == "__main__":
    unittest.main()
