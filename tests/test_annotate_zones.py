"""Regression tests for camera-specific polygon editing and persistence."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))

from annotate_zones import ZoneAnnotationUI
from inference.zones import (
    ZoneAssigner,
    camera_config_path,
    create_config,
    load_camera_config,
    normalize_polygon,
    save_camera_config,
    validate_config,
)


def existing_zone(name="Lobby", polygon=None):
    return {
        "zone_id": "lobby-id",
        "name": name,
        "polygon": polygon or [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
        "capacity": 20,
        "category": None,
        "thresholds": {"low_max": 0.5, "medium_max": 0.8},
    }


def make_ui(
    camera_id="Camera 1",
    frame=None,
    config=None,
    input_func=None,
    output=None,
):
    frame = (
        np.zeros((100, 100, 3), dtype=np.uint8)
        if frame is None
        else frame
    )
    config = create_config(camera_id, frame) if config is None else config
    output = [] if output is None else output
    return ZoneAnnotationUI(
        frame,
        config,
        input_func=input_func,
        output_fn=output.append,
    )


def click_points(ui, points):
    for x, y in points:
        ui._mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)


class InteractiveZoneCreationTests(unittest.TestCase):
    def test_three_clicked_points_create_a_default_zone(self):
        ui = make_ui()
        ui.start_drawing()
        click_points(ui, [(10, 10), (80, 10), (80, 80)])
        ui._finish_polygon()

        zone = ui.config["zones"][0]
        self.assertEqual(zone["name"], "Zone 1")
        self.assertEqual(zone["zone_id"], "zone-1")
        self.assertEqual(len(zone["polygon"]), 3)
        self.assertEqual(zone["capacity"], 20)
        self.assertIsNone(ui.drawing_kind)

    def test_polygons_with_more_than_three_points_are_supported(self):
        ui = make_ui()
        ui.start_drawing()
        click_points(ui, [(10, 10), (70, 10), (90, 50), (70, 90), (10, 90)])
        ui._finish_polygon()

        self.assertEqual(len(ui.config["zones"][0]["polygon"]), 5)

    def test_clicking_starting_point_automatically_closes_polygon(self):
        ui = make_ui()
        ui.start_drawing()
        click_points(ui, [(10, 10), (80, 10), (80, 80)])
        ui._mouse(cv2.EVENT_LBUTTONDOWN, 11, 10, 0, None)

        self.assertEqual(len(ui.config["zones"]), 1)
        self.assertEqual(len(ui.config["zones"][0]["polygon"]), 3)
        self.assertIsNone(ui.drawing_kind)

    def test_undo_clear_and_redraw_actions_manage_pending_points(self):
        ui = make_ui()
        ui.start_drawing()
        click_points(ui, [(10, 10), (80, 10), (80, 80)])
        ui.undo_point()
        self.assertEqual(len(ui.drawing), 2)

        ui.clear_drawing()
        self.assertEqual(ui.drawing, [])
        click_points(ui, [(20, 20), (80, 20), (80, 80), (20, 80)])
        ui._finish_polygon()
        self.assertEqual(len(ui.config["zones"][0]["polygon"]), 4)

    def test_duplicate_and_out_of_bounds_points_are_rejected(self):
        output = []
        ui = make_ui(output=output)
        ui.start_drawing()
        self.assertTrue(ui.add_point(10, 10))
        self.assertFalse(ui.add_point(10, 10))
        self.assertFalse(ui.add_point(100, 40))
        self.assertEqual(ui.drawing, [(10, 10)])
        self.assertTrue(any("outside" in message for message in output))
        self.assertTrue(any("duplicates" in message for message in output))
        with self.assertRaisesRegex(ValueError, "duplicate consecutive"):
            normalize_polygon(
                [(10, 10), (80, 10), (80, 10), (10, 80)],
                frame_width=100,
                frame_height=100,
            )

    def test_fewer_than_three_points_and_self_intersections_are_rejected(self):
        output = []
        ui = make_ui(output=output)
        ui.start_drawing()
        click_points(ui, [(10, 10), (80, 10)])
        ui._finish_polygon()
        self.assertEqual(ui.config["zones"], [])
        self.assertEqual(len(ui.drawing), 2)

        ui.clear_drawing()
        click_points(ui, [(10, 10), (90, 90), (10, 90), (80, 10)])
        ui._finish_polygon()
        self.assertEqual(ui.config["zones"], [])
        self.assertTrue(any("self-intersect" in message for message in output))
        self.assertEqual(len(ui.drawing), 4)

    def test_normalization_uses_image_dimensions_and_validates_bounds(self):
        normalized = normalize_polygon(
            [(10, 5), (90, 5), (90, 45)],
            frame_width=100,
            frame_height=50,
        )
        np.testing.assert_allclose(
            normalized,
            [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]],
        )
        with self.assertRaisesRegex(ValueError, "image bounds"):
            normalize_polygon(
                [(-1, 5), (90, 5), (90, 45)],
                frame_width=100,
                frame_height=50,
            )
        with self.assertRaisesRegex(ValueError, "dimensions"):
            normalize_polygon([(1, 1), (2, 1), (2, 2)], 0, 10)

    def test_default_names_and_identifiers_skip_existing_values(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = create_config("Camera 1", frame, zones=[
            existing_zone("Zone 1", [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]]),
            {
                **existing_zone("Lobby"),
                "zone_id": "zone-2",
            },
        ])
        ui = make_ui(config=config)
        ui.start_drawing()
        click_points(ui, [(50, 50), (90, 50), (90, 90)])
        ui._finish_polygon()

        self.assertEqual(ui.config["zones"][-1]["name"], "Zone 3")
        self.assertEqual(ui.config["zones"][-1]["zone_id"], "zone-3")

    def test_redrawing_a_selected_zone_replaces_only_its_polygon(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = create_config("Camera 1", frame, zones=[existing_zone()])
        ui = make_ui(frame=frame, config=config)
        ui.selected = ("zone", 0)

        self.assertTrue(ui.redraw_selected_zone())
        click_points(ui, [(10, 10), (80, 10), (80, 80), (10, 80)])
        ui._finish_polygon()

        self.assertEqual(len(ui.config["zones"]), 1)
        self.assertEqual(ui.config["zones"][0]["zone_id"], "lobby-id")
        self.assertEqual(ui.config["zones"][0]["name"], "Lobby")
        self.assertEqual(
            ui.config["zones"][0]["polygon"],
            [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8], [0.1, 0.8]],
        )

    def test_incompatible_image_aspect_ratio_rejects_polygon_creation(self):
        output = []
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = create_config("Camera 1", frame)
        ui = make_ui(
            frame=np.zeros((100, 200, 3), dtype=np.uint8),
            config=config,
            output=output,
        )
        ui.start_drawing()
        click_points(ui, [(10, 10), (180, 10), (180, 80)])
        ui._finish_polygon()

        self.assertEqual(ui.config["zones"], [])
        self.assertTrue(any("aspect ratio" in message for message in output))

    def test_window_is_destroyed_even_when_displaying_raises(self):
        ui = make_ui()
        with mock.patch.object(ZoneAnnotationUI, "_draw", return_value=np.zeros((1, 1, 3), dtype=np.uint8)), mock.patch.object(
            cv2, "namedWindow"
        ), mock.patch.object(cv2, "setMouseCallback"), mock.patch.object(
            cv2,
            "imshow",
            side_effect=RuntimeError("display failed"),
        ), mock.patch.object(cv2, "destroyWindow") as destroy_window:
            with self.assertRaisesRegex(RuntimeError, "display failed"):
                ui.run(Path("unused"))

        destroy_window.assert_called_once()


class ZoneConfigurationWorkflowTests(unittest.TestCase):
    def test_first_zone_save_creates_missing_directory_and_monitor_can_load_it(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        ui = make_ui()
        ui.start_drawing()
        click_points(ui, [(10, 10), (80, 10), (80, 80)])
        ui._finish_polygon()
        with tempfile.TemporaryDirectory() as temporary:
            config_dir = Path(temporary) / "nested" / "camera-zones"
            ui.input_func = lambda _prompt: "y"
            ui._save(config_dir)
            loaded = load_camera_config(config_dir, "Camera 1")

        self.assertTrue(ui.saved)
        self.assertEqual(loaded["reference_frame"]["width"], frame.shape[1])
        self.assertEqual(loaded["reference_frame"]["height"], frame.shape[0])
        self.assertEqual(loaded["zones"][0]["zone_id"], "zone-1")
        self.assertEqual(ZoneAssigner(loaded).config["camera_id"], "Camera 1")
        overlay = ZoneAnnotationUI(
            np.zeros((100, 100, 3), dtype=np.uint8),
            loaded,
        )._draw()
        self.assertGreater(int(overlay[30, 60].sum()), 0)
        self.assertNotEqual(
            tuple(overlay[30, 60]),
            (40, 220, 40),
        )

    def test_adding_a_zone_preserves_existing_zone_and_camera_files_are_separate(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        first = create_config("Camera 1", frame, zones=[existing_zone()])
        second = create_config("Camera 2", frame, zones=[existing_zone("Reception")])
        with tempfile.TemporaryDirectory() as temporary:
            config_dir = Path(temporary) / "camera-zones"
            save_camera_config(config_dir, first)
            save_camera_config(config_dir, second)
            loaded_first = load_camera_config(config_dir, "Camera 1")
            ui = make_ui(config=loaded_first)
            ui.start_drawing()
            click_points(ui, [(50, 50), (90, 50), (90, 90)])
            ui._finish_polygon()
            ui.input_func = lambda _prompt: "y"
            ui._save(config_dir)

            updated_first = load_camera_config(config_dir, "Camera 1")
            unchanged_second = load_camera_config(config_dir, "Camera 2")

        self.assertEqual([zone["name"] for zone in updated_first["zones"]], ["Lobby", "Zone 1"])
        self.assertEqual(updated_first["zones"][0], first["zones"][0])
        self.assertEqual([zone["name"] for zone in unchanged_second["zones"]], ["Reception"])

    def test_existing_reference_dimensions_are_not_replaced_by_editor_frame(self):
        original_frame = np.zeros((50, 100, 3), dtype=np.uint8)
        larger_frame = np.zeros((100, 200, 3), dtype=np.uint8)
        config = create_config("Camera 1", original_frame)
        ui = make_ui(frame=larger_frame, config=config)
        ui.start_drawing()
        click_points(ui, [(20, 20), (180, 20), (180, 80)])
        ui._finish_polygon()
        ui.input_func = lambda _prompt: "y"

        with tempfile.TemporaryDirectory() as temporary:
            ui._save(temporary)
            loaded = load_camera_config(temporary, "Camera 1")

        self.assertEqual(loaded["reference_frame"]["width"], 100)
        self.assertEqual(loaded["reference_frame"]["height"], 50)

    def test_missing_and_malformed_configuration_files_are_clear(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIsNone(load_camera_config(temporary, "Camera 1"))
            path = camera_config_path(temporary, "Camera 1")
            path.write_text("{malformed json", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Could not load camera configuration"):
                load_camera_config(temporary, "Camera 1")

    def test_zone_ids_must_be_unique_and_existing_id_less_schema_remains_valid(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        entry = existing_zone("Entry")
        reception = existing_zone("Reception")
        reception["zone_id"] = "reception-id"
        config = create_config("Camera 1", frame, zones=[entry, reception])
        config["zones"][1]["zone_id"] = config["zones"][0]["zone_id"]
        with self.assertRaisesRegex(ValueError, "zone_id.*duplicated"):
            validate_config(config)

        config["zones"][1].pop("zone_id")
        validate_config(config)
        config["zones"][1]["zone_id"] = None
        with self.assertRaisesRegex(ValueError, "zone_id must be"):
            validate_config(config)

    def test_missing_required_fields_and_zero_area_polygons_are_rejected(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = create_config("Camera 1", frame)
        del config["zones"]
        with self.assertRaisesRegex(ValueError, "zones must be a list"):
            validate_config(config)

        ui = make_ui()
        ui.start_drawing()
        click_points(ui, [(10, 10), (50, 50), (90, 90)])
        ui._finish_polygon()
        self.assertEqual(ui.config["zones"], [])

    def test_invalid_frame_dimensions_and_empty_save_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "reference frame"):
            create_config("Camera 1", np.zeros((0, 100, 3), dtype=np.uint8))

        output = []
        ui = make_ui(output=output)
        with tempfile.TemporaryDirectory() as temporary:
            ui.input_func = lambda _prompt: "y"
            ui._save(temporary)
            self.assertFalse(camera_config_path(temporary, "Camera 1").exists())
        self.assertTrue(any("at least one zone" in message for message in output))

    def test_atomic_save_reports_write_failure(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = create_config("Camera 1", frame, zones=[existing_zone()])

        with tempfile.TemporaryDirectory() as temporary, mock.patch(
            "inference.zones.tempfile.NamedTemporaryFile",
            side_effect=PermissionError("permission denied"),
        ):
            with self.assertRaisesRegex(OSError, "Could not save camera configuration"):
                save_camera_config(temporary, config)


if __name__ == "__main__":
    unittest.main()
