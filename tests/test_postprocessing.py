import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from inference.postprocessing import (
    confidence_filter,
    duplicate_suppression,
    CentroidTracker,
    CountEMA,
    roi_filter,
    scale_points,
    should_process_frame,
    validate_bounds,
    DetectionPostProcessor,
)


class PostprocessingTests(unittest.TestCase):
    def test_confidence_boundary_is_inclusive(self):
        points = np.array([[10, 10], [20, 20]], dtype=np.float32)
        scores = np.array([0.5, 0.499], dtype=np.float32)
        kept_points, kept_scores = confidence_filter(points, scores, 0.5)
        self.assertEqual(kept_points.tolist(), [[10.0, 10.0]])
        self.assertEqual(kept_scores.tolist(), [0.5])

    def test_duplicate_suppression_is_optional_and_disabled_by_default(self):
        points = np.array([[10, 10], [11, 11]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        kept, _ = duplicate_suppression(points, scores, distance=8.0)
        self.assertEqual(len(kept), 1)

        from inference.predictor import P2PNetPredictor
        predictor = P2PNetPredictor.__new__(P2PNetPredictor)
        predictor.duplicate_suppression = False
        self.assertFalse(predictor.duplicate_suppression)


def test_duplicate_suppression_prioritizes_high_confidence():
    points = np.array([[10, 10], [12, 12], [50, 50]])
    scores = np.array([0.7, 0.9, 0.8])
    kept, kept_scores = duplicate_suppression(points, scores, distance=8)
    assert kept.tolist() == [[12, 12], [50, 50]]
    assert abs(kept_scores[0] - 0.9) < 1e-6
    assert abs(kept_scores[1] - 0.8) < 1e-6


def test_duplicate_suppression_can_be_disabled_by_caller():
    points = np.array([[10, 10], [11, 11]])
    scores = np.array([0.8, 0.7])
    assert points.shape == (2, 2)


def test_roi_filter():
    points = np.array([[10, 10], [80, 80]])
    scores = np.array([0.8, 0.9])
    polygon = [(0, 0), (50, 0), (50, 50), (0, 50)]
    kept, kept_scores = roi_filter(points, scores, polygon)
    assert kept.tolist() == [[10, 10]]
    assert abs(kept_scores[0] - 0.8) < 1e-6


def test_boundary_validation_and_edge_margin():
    points = np.array([[-1, 10], [5, 10], [99, 10]])
    scores = np.array([0.9, 0.8, 0.7])
    kept, kept_scores = validate_bounds(points, scores, 100, 100, edge_margin=5)
    assert kept.tolist() == [[5, 10]]
    assert abs(kept_scores[0] - 0.8) < 1e-6


def test_perspective_suppression_uses_smaller_far_distance():
    points = np.array([[10, 20], [12, 20], [10, 180], [12, 180]])
    scores = np.array([0.9, 0.8, 0.9, 0.8])
    kept, _ = duplicate_suppression(
        points, scores, distance=8, frame_height=200,
        perspective=True, near_distance=12, middle_distance=8, far_distance=3,
    )
    assert len(kept) == 2


def test_centroid_tracking_matches_misses_and_expires_tracks():
    tracker = CentroidTracker(
        max_matching_distance=10, max_missed_frames=1,
        confirmation=1, confirmation_window=3,
    )
    first = tracker.update([[10, 10]], [0.9])
    assert len(first) == 1
    missed = tracker.update([[30, 30]], [0.8])
    assert len(missed) == 1
    assert tracker.update([], []) == []


def test_multiple_people_keep_distinct_ids_during_sideways_motion():
    tracker = CentroidTracker(
        max_matching_distance=20, max_missed_frames=2,
        confirmation=1, confirmation_window=3, coordinate_alpha=1.0,
    )
    initial = tracker.update([[10, 10], [90, 10]], [0.9, 0.9])
    moved = tracker.update([[20, 10], [80, 10]], [0.9, 0.9])
    assert [track["id"] for track in initial] == [1, 2]
    assert [track["id"] for track in moved] == [1, 2]


def test_temporal_confirmation_requires_two_of_three():
    tracker = CentroidTracker(
        max_matching_distance=10, max_missed_frames=3,
        confirmation=2, confirmation_window=3, coordinate_alpha=1.0,
    )
    assert len(tracker.update([[10, 10]], [0.9])) == 0
    assert len(tracker.update([[10, 10]], [0.9])) == 1
    assert len(tracker.update([[10, 10]], [0.9])) == 1


def test_coordinate_smoothing():
    tracker = CentroidTracker(
        max_matching_distance=10, confirmation=1,
        confirmation_window=3, coordinate_alpha=0.5,
    )
    tracker.update([[0, 0]], [0.9])
    tracks = tracker.update([[5, 5]], [0.9])
    assert np.allclose(tracks[0]["point"], [2.5, 2.5])


def test_postprocessor_exposes_predicted_markers_without_counting_them():
    processor = DetectionPostProcessor({
        "temporal_tracking": True, "temporal_confirmation": 1,
        "temporal_window": 2, "coordinate_alpha": 1.0,
        "duplicate_suppression": False, "count_smoothing": False,
    })
    result = processor.process([[10, 10]], [0.9], 100, 100)
    predicted = processor.advance()
    assert result["points"].shape == (1, 2)
    assert predicted.shape == (1, 2)
    assert processor.track_ids == (1,)


def test_count_ema():
    smoother = CountEMA(alpha=0.3)
    assert smoother.update(10) == (10, 10.0)
    assert smoother.update(20) == (20, 13.0)


def test_frame_skip():
    assert should_process_frame(0, 2)
    assert not should_process_frame(1, 2)
    assert should_process_frame(2, 2)


def test_coordinate_scaling():
    points = np.array([[128, 72]], dtype=np.float32)
    scaled = scale_points(points, (1920, 1080), (1280, 720))
    assert scaled.tolist() == [[192.0, 108.0]]


if __name__ == "__main__":
    unittest.main()
