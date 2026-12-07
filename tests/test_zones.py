"""Tests for polygon validation, camera zone files, and occupancy assignment."""

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))

from inference.zones import (
    AsyncWindowMedianAggregator,
    WindowMedianAggregator,
    assign_points_to_zones,
    camera_config_path,
    check_frame_compatibility,
    create_config,
    denormalize_polygon,
    find_camera_config_path,
    load_camera_config,
    normalize_polygon,
    occupancy_details,
    polygons_overlap,
    points_in_polygon,
    save_camera_config,
    validate_config,
    validate_polygon,
    zone_overlaps,
)
from annotate_zones import load_reference_frame


def make_config():
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    config = create_config("north entrance", frame)
    config["zones"] = [
        {
            "name": "Lobby",
            "polygon": [[0.1, 0.1], [0.6, 0.1], [0.6, 0.9], [0.1, 0.9]],
            "capacity": 10,
            "category": "public",
            "thresholds": {"low_max": 0.4, "medium_max": 0.8},
        },
        {
            "name": "Queue",
            "polygon": [[0.5, 0.1], [0.9, 0.1], [0.9, 0.9], [0.5, 0.9]],
            "capacity": 4,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.75},
        },
    ]
    return validate_config(config)


class ZoneGeometryTests(unittest.TestCase):
    def test_polygon_creation_validation_and_boundary_membership(self):
        polygon = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
        self.assertEqual(len(validate_polygon(polygon)), 4)
        self.assertEqual(points_in_polygon([[0.5, 0.5], [0.1, 0.5], [0.0, 0.5]], polygon), [True, True, False])
        for invalid in (
            [[0, 0], [1, 1]],
            [[0, 0], [1, 1], [0, 1], [1, 0]],
            [[0, 0], [1, 0], [0, 1.1]],
        ):
            with self.subTest(polygon=invalid), self.assertRaises(ValueError):
                validate_polygon(invalid)

    def test_overlap_detection_and_touching_boundaries(self):
        first = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.8], [0.1, 0.8]]
        overlapping = [[0.4, 0.2], [0.8, 0.2], [0.8, 0.9], [0.4, 0.9]]
        touching = [[0.5, 0.1], [0.9, 0.1], [0.9, 0.8], [0.5, 0.8]]
        self.assertTrue(polygons_overlap(first, overlapping))
        self.assertFalse(polygons_overlap(first, touching))
        self.assertEqual(zone_overlaps(make_config()), [("Lobby", "Queue")])

    def test_normalized_coordinates_scale_across_resolutions(self):
        source = [[20, 10], [180, 10], [180, 90], [20, 90]]
        normalized = normalize_polygon(source, 200, 100)
        at_same_aspect_ratio = denormalize_polygon(normalized, 1000, 500)
        np.testing.assert_allclose(at_same_aspect_ratio, [[100, 50], [900, 50], [900, 450], [100, 450]])

    def test_exclusion_regions_and_floor_boundary_filter_predictions(self):
        config = make_config()
        config["exclusion_regions"] = [{
            "name": "Pillar",
            "polygon": [[0.2, 0.2], [0.3, 0.2], [0.3, 0.4], [0.2, 0.4]],
        }]
        config["floor_boundary"] = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
        validate_config(config)
        points = np.asarray([[75, 60], [45, 100], [240, 100], [20, 20], [290, 100]], dtype=np.float32)
        counts = assign_points_to_zones(points, config, 300, 200)
        self.assertEqual(counts, {"Lobby": 1, "Queue": 1})

    def test_first_configured_zone_owns_overlap_and_point_is_not_double_assigned(self):
        config = make_config()
        counts = assign_points_to_zones(np.asarray([[165, 100]], dtype=np.float32), config, 300, 200)
        self.assertEqual(counts, {"Lobby": 1, "Queue": 0})
        self.assertEqual(sum(counts.values()), 1)

    def test_optional_position_estimator_maps_head_points_to_ground_contacts(self):
        config = make_config()
        config["zones"] = [{
            "name": "Lower floor",
            "polygon": [[0.1, 0.6], [0.5, 0.6], [0.5, 0.9], [0.1, 0.9]],
            "capacity": 5,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.8},
        }]
        head_points = np.asarray([[75, 50], [75, 50]], dtype=np.float32)
        without_estimator = assign_points_to_zones(head_points, config, 300, 200)
        with_estimator = assign_points_to_zones(
            head_points,
            config,
            300,
            200,
            footpoint_estimator=lambda unique_points, _frame: unique_points + [0, 100],
        )
        self.assertEqual(without_estimator, {"Lower floor": 0})
        self.assertEqual(with_estimator, {"Lower floor": 1})

    def test_homography_calibration_maps_reference_points_and_rejects_collinear_input(self):
        config = make_config()
        config["zones"] = [config["zones"][0]]
        config["ground_calibration"] = {
            "image_points": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "ground_points": [[0, 0], [10, 0], [10, 10], [0, 10]],
        }
        validate_config(config)
        counts = assign_points_to_zones(np.asarray([[90, 100]], dtype=np.float32), config, 300, 200)
        self.assertEqual(counts, {"Lobby": 1})

        config["ground_calibration"]["image_points"] = [[0, 0], [0.3, 0], [0.6, 0], [1, 0]]
        with self.assertRaisesRegex(ValueError, "not be collinear"):
            validate_config(config)

    def test_frame_resolution_and_significant_framing_changes_are_reported(self):
        reference = np.zeros((120, 160, 3), dtype=np.uint8)
        config = create_config("camera-a", reference)
        same_aspect = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(check_frame_compatibility(config, same_aspect), [])
        changed_framing = np.zeros_like(reference)
        for y in range(0, 120, 20):
            for x in range(0, 160, 20):
                if (x // 20 + y // 20) % 2:
                    changed_framing[y:y + 20, x:x + 20] = 255
        warnings = check_frame_compatibility(config, changed_framing)
        self.assertTrue(any("framing may have changed" in warning for warning in warnings))

        portrait = np.zeros((320, 160, 3), dtype=np.uint8)
        self.assertTrue(any("aspect ratio changed" in warning for warning in check_frame_compatibility(config, portrait)))

    def test_capacity_percentage_and_status_thresholds(self):
        details = occupancy_details({"Lobby": 8, "Queue": 4}, make_config())
        self.assertEqual(details["Lobby"]["status"], "Medium")
        self.assertEqual(details["Queue"]["status"], "High")
        self.assertEqual(details["Queue"]["percentage"], 100)


class ZonePersistenceTests(unittest.TestCase):
    def test_reference_snapshot_loads_without_opening_a_camera(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = Path(temp_dir) / "snapshot.png"
            expected = np.full((32, 48, 3), 127, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(snapshot), expected))
            frame = load_reference_frame(snapshot, 0)
            self.assertEqual(frame.shape, expected.shape)
            with self.assertRaisesRegex(ValueError, "frame-index"):
                load_reference_frame(snapshot, 1)

    def test_camera_config_save_load_and_isolation(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = save_camera_config(temp_dir, config)
            self.assertEqual(path, camera_config_path(temp_dir, "north entrance"))
            loaded = load_camera_config(temp_dir, "north entrance")
            self.assertEqual(loaded, config)
            self.assertIsNone(load_camera_config(temp_dir, "south entrance"))
            other = create_config("south entrance", np.zeros((200, 300, 3), dtype=np.uint8))
            save_camera_config(temp_dir, other)
            self.assertNotEqual(
                camera_config_path(temp_dir, "north entrance"),
                camera_config_path(temp_dir, "south entrance"),
            )
            self.assertEqual(load_camera_config(temp_dir, "north entrance")["zones"], config["zones"])

    def test_existing_camera_config_is_found_by_camera_id_when_filename_is_legacy(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "north-entrance.json"
            path.write_text(json.dumps(config), encoding="utf-8")

            self.assertEqual(
                find_camera_config_path(temp_dir, "north entrance"),
                path,
            )
            self.assertEqual(load_camera_config(temp_dir, "north entrance"), config)

    def test_saved_json_has_version_camera_frame_and_custom_zone_settings(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = save_camera_config(temp_dir, config)
            document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(document["version"], 1)
        self.assertEqual(document["reference_frame"]["width"], 300)
        self.assertEqual(document["zones"][0]["capacity"], 10)
        self.assertEqual(document["zones"][0]["category"], "public")


class OccupancyWindowTests(unittest.TestCase):
    def test_four_second_window_uses_per_zone_medians_and_total_is_sum(self):
        aggregator = WindowMedianAggregator(["Lobby", "Queue"], 4, start_time=0)
        self.assertIsNone(aggregator.add({"Lobby": 1, "Queue": 3}, 0))
        self.assertIsNone(aggregator.add({"Lobby": 9, "Queue": 1}, 1))
        self.assertIsNone(aggregator.add({"Lobby": 2, "Queue": 4}, 2))
        publication = aggregator.add({"Lobby": 4, "Queue": 2}, 4)
        self.assertEqual(publication["zone_counts"], {"Lobby": 2, "Queue": 3})
        self.assertEqual(publication["total"], sum(publication["zone_counts"].values()))
        self.assertEqual(publication["sample_count"], 3)
        self.assertEqual(aggregator.last_published, publication)

    def test_empty_and_interrupted_windows_preserve_last_publication(self):
        aggregator = WindowMedianAggregator(["Lobby"], 4)
        self.assertIsNone(aggregator.add({"Lobby": 2}, 0))
        published = aggregator.advance(4)
        self.assertEqual(published["zone_counts"], {"Lobby": 2})
        self.assertIsNone(aggregator.advance(8))
        self.assertEqual(aggregator.last_published, published)
        self.assertIsNone(aggregator.add({"Lobby": 5}, 8))
        partial = aggregator.flush()
        self.assertEqual(partial["total"], 5)
        self.assertEqual(aggregator.seconds_until_update(8), 4)

    def test_aggregation_rejects_missing_or_invalid_zone_counts(self):
        aggregator = WindowMedianAggregator(["Lobby"], 4)
        with self.assertRaises(ValueError):
            aggregator.add({}, 0)
        with self.assertRaises(ValueError):
            aggregator.add({"Lobby": -1}, 0)

    def test_async_aggregator_accepts_samples_and_publishes_on_worker(self):
        aggregator = AsyncWindowMedianAggregator(["Lobby"], 4, start_time=0)
        aggregator.submit({"Lobby": 1}, 0)
        aggregator.submit({"Lobby": 3}, 1)
        aggregator.submit({"Lobby": 2}, 4)
        publication = aggregator.close()
        self.assertEqual(publication["zone_counts"], {"Lobby": 2})
        self.assertEqual(publication["total"], 2)
        self.assertEqual(publication["sample_count"], 1)
        self.assertEqual(aggregator.published_updates[0]["zone_counts"], {"Lobby": 2})
        self.assertEqual(aggregator.published_updates[0]["sample_count"], 2)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            aggregator.submit({"Lobby": 1}, 5)

    def test_async_sample_submission_does_not_wait_for_median_worker(self):
        worker_entered = threading.Event()
        allow_worker = threading.Event()
        original_add = WindowMedianAggregator.add

        def delayed_add(instance, counts, timestamp):
            worker_entered.set()
            allow_worker.wait(timeout=2)
            return original_add(instance, counts, timestamp)

        with mock.patch(
            "inference.zones.WindowMedianAggregator.add",
            delayed_add,
        ):
            aggregator = AsyncWindowMedianAggregator(["Lobby"], 4, start_time=0)
            aggregator.submit({"Lobby": 1}, 0)
            self.assertTrue(worker_entered.wait(timeout=1))
            submitted_at = time.perf_counter()
            aggregator.submit({"Lobby": 2}, 1)
            submission_duration = time.perf_counter() - submitted_at
            allow_worker.set()
            publication = aggregator.close()

        self.assertLess(submission_duration, 0.05)
        self.assertEqual(publication["zone_counts"], {"Lobby": 2})


if __name__ == "__main__":
    unittest.main()
