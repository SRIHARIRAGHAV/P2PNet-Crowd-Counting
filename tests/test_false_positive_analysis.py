"""Tests for count-threshold analysis and diagnostic inference reporting."""

import sys
import unittest
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.false_positive_analysis import (
    metrics_for_predictions,
    spatial_match,
)


class FalsePositiveAnalysisTests(unittest.TestCase):
    def test_spatial_match_is_one_to_one_within_radius(self):
        predictions = [
            (10.0, 10.0, 0.9),
            (11.0, 11.0, 0.8),
            (100.0, 100.0, 0.7),
        ]
        ground_truth = [
            np.asarray([10.0, 10.0]),
            np.asarray([11.0, 11.0]),
        ]
        pairs, unmatched_predictions, unmatched_gt = spatial_match(
            predictions, ground_truth, radius=5.0
        )
        self.assertEqual(len(pairs), 2)
        self.assertEqual(unmatched_predictions, [2])
        self.assertEqual(unmatched_gt, [])

    def test_threshold_metrics_distinguish_fp_and_fn(self):
        frame_results = [{
            "predictions": [
                (10.0, 10.0, 0.90),
                (100.0, 100.0, 0.40),
            ],
            "ground_truth": [
                np.asarray([10.0, 10.0]),
                np.asarray([20.0, 20.0]),
            ],
            "matching_radius": 15.0,
        }]
        rows = metrics_for_predictions(frame_results, [0.30, 0.50, 0.80])
        by_threshold = {row["threshold"]: row for row in rows}
        self.assertEqual(by_threshold[0.30]["tp"], 1)
        self.assertEqual(by_threshold[0.30]["fp"], 1)
        self.assertEqual(by_threshold[0.30]["fn"], 1)
        self.assertEqual(by_threshold[0.80]["tp"], 1)
        self.assertEqual(by_threshold[0.80]["fp"], 0)
        self.assertEqual(by_threshold[0.80]["fn"], 1)
        self.assertAlmostEqual(by_threshold[0.80]["mae"], 1.0)

    def test_no_ground_truth_does_not_invent_fp_metrics(self):
        frame_results = [{
            "predictions": [(10.0, 10.0, 0.90)],
            "ground_truth": None,
            "matching_radius": 15.0,
        }]
        rows = metrics_for_predictions(frame_results, [0.50])
        self.assertEqual(rows[0]["tp"], 0)
        self.assertEqual(rows[0]["fp"], 0)
        self.assertEqual(rows[0]["fn"], 0)
        self.assertIsNone(rows[0]["mae"])


if __name__ == "__main__":
    unittest.main()
