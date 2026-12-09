"""Tests for multi-camera zone counts, reconnection state, and dashboard layout."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))

import predict_video
from inference.zones import create_config


def camera_zone_config(camera_id, zones):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    config = create_config(camera_id, frame)
    config["zones"] = zones
    return config


def zone(name, polygon):
    return {
        "name": name,
        "polygon": polygon,
        "capacity": 20,
        "category": None,
        "thresholds": {"low_max": 0.5, "medium_max": 0.8},
    }


class ScriptedReader:
    def __init__(self, frame):
        self.frame = frame
        self.calls = 0
        self.stopped = False

    def start(self):
        return None

    def get_latest(self, _after_sequence, timeout=0):
        self.calls += 1
        if self.calls == 1:
            return 1, self.frame.copy(), 1.0, "CONNECTED", False, None
        return (
            1,
            None,
            1.0,
            "DISCONNECTED",
            True,
            "camera unavailable",
        )

    def stop(self):
        self.stopped = True
        return True


class StepClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        value = self.value
        self.value += 2.5
        return value


class MultiCameraDashboardTests(unittest.TestCase):
    def test_dashboard_grid_shapes_cover_two_three_four_and_more_cameras(self):
        self.assertEqual(predict_video.camera_grid_shape(2), (1, 2))
        self.assertEqual(predict_video.camera_grid_shape(3), (2, 2))
        self.assertEqual(predict_video.camera_grid_shape(4), (2, 2))
        self.assertEqual(predict_video.camera_grid_shape(5), (2, 3))

    def test_dashboard_renderer_builds_one_four_camera_canvas(self):
        monitors = [
            {
                "camera": {
                    "camera_id": f"Camera {index}",
                    "name": f"Display {index}",
                    "zone_config": None,
                },
                "display_status": "CONNECTED",
                "latest_frame": np.full(
                    (40, 60, 3),
                    index * 30,
                    dtype=np.uint8,
                ),
                "last_points": None,
                "marker_radius": 2,
                "count": index,
                "inference_ms": 20.0,
            }
            for index in range(1, 5)
        ]

        dashboard = predict_video.render_camera_dashboard(
            "Zone 2",
            "Reception and Corridors",
            monitors,
            total_count=10,
            unavailable_count=0,
            display_bounds=(800, 500),
        )

        self.assertEqual(dashboard.shape, (500, 800, 3))
        self.assertTrue(np.any(dashboard[48:, :, :] != 0))

    def test_dashboard_keeps_error_tiles_for_missing_or_disconnected_cameras(self):
        monitors = [
            {
                "camera": {
                    "camera_id": "Camera 1",
                    "name": "Entrance",
                    "zone_config": None,
                },
                "display_status": "DISCONNECTED",
                "latest_frame": None,
                "failure_reason": "RTSP connection failed",
                "count": None,
                "last_points": None,
                "marker_radius": 2,
                "inference_ms": None,
            },
            {
                "camera": {
                    "camera_id": "Camera 2",
                    "name": "Reception",
                    "zone_config": None,
                },
                "display_status": "CONNECTED - NO ZONE CONFIG",
                "latest_frame": np.zeros((20, 20, 3), dtype=np.uint8),
                "display_error": "No saved camera polygons",
                "count": None,
                "last_points": None,
                "marker_radius": 2,
                "inference_ms": None,
            },
        ]

        dashboard = predict_video.render_camera_dashboard(
            "Zone 1",
            "Main Building",
            monitors,
            total_count=None,
            unavailable_count=2,
            display_bounds=(640, 360),
        )

        self.assertEqual(dashboard.shape, (360, 640, 3))
        self.assertGreater(int(dashboard.sum()), 0)

    def test_zone_total_sums_known_camera_counts_and_marks_unknown_counts(self):
        monitors = [
            {"camera": {"camera_id": "Camera 1"}, "last_prediction": (10, 12)},
            {"camera": {"camera_id": "Camera 2"}, "last_prediction": (8, 8)},
            {"camera": {"camera_id": "Camera 3"}, "last_prediction": None},
        ]

        self.assertEqual(
            predict_video.zone_camera_count_summary(monitors),
            (20, 1),
        )
        self.assertEqual(
            predict_video.zone_camera_count_summary([
                {"camera": {"camera_id": "Camera 1"}, "last_prediction": None}
            ]),
            (None, 1),
        )
        with self.assertRaisesRegex(ValueError, "appears more than once"):
            predict_video.zone_camera_count_summary([
                {"camera": {"camera_id": "Camera 1"}, "last_prediction": (1, 2)},
                {"camera": {"camera_id": "Camera 1"}, "last_prediction": (1, 3)},
            ])

    def test_selected_monitoring_group_counts_all_people_without_zone_overlays(self):
        left = zone(
            "Entry",
            [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
        )
        right = zone(
            "Exit",
            [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
        )
        configurations = [
            camera_zone_config("Camera 1", [left, right]),
            camera_zone_config("Camera 2", [left]),
            camera_zone_config("Camera 3", [left]),
            None,
        ]
        points_by_camera = {
            1: np.asarray([[25.0, 50.0], [75.0, 50.0]], dtype=np.float32),
            2: np.asarray([[25.0, 50.0]], dtype=np.float32),
            3: np.asarray([[25.0, 50.0], [75.0, 50.0]], dtype=np.float32),
            4: np.asarray([[25.0, 50.0]], dtype=np.float32),
        }
        cameras = []
        for index, config in enumerate(configurations, start=1):
            cameras.append({
                "camera_id": f"Camera {index}",
                "name": ["Main Entrance", "Reception", "Corridor", "Exit"][index - 1],
                "zone_config": config,
                "reader": ScriptedReader(
                    np.full((100, 100, 3), index, dtype=np.uint8)
                ),
                "sequence": 0,
            })
        monitoring_zone = {
            "id": "Zone 2",
            "name": "Reception and Corridors",
            "camera_ids": [camera["camera_id"] for camera in cameras],
        }
        args = SimpleNamespace(
            show_video=True,
            report_interval=1,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
            marker_radius=2,
        )
        output = []
        dashboard_frames = []
        keypresses = iter([-1, ord("q")])

        with mock.patch.object(
            predict_video,
            "prepare_and_infer",
            side_effect=lambda frame, *_args: (
                points_by_camera[int(frame[0, 0, 0])],
                20.0,
                0.0,
                0.0,
            ),
        ), mock.patch.object(
            predict_video,
            "warn_if_camera_frame_changed",
        ), mock.patch.object(
            predict_video,
            "available_display_bounds",
            return_value=(800, 500),
        ), mock.patch.object(
            predict_video,
            "_draw_camera_polygons",
        ) as draw_polygons, mock.patch.object(
            predict_video,
            "draw_head_points",
        ) as draw_points, mock.patch.object(
            predict_video.time,
            "monotonic",
            return_value=0.0,
        ), mock.patch.object(
            predict_video.cv2,
            "namedWindow",
        ) as named_window, mock.patch.object(
            predict_video.cv2,
            "imshow",
            side_effect=lambda _name, image: dashboard_frames.append(image.copy()),
        ), mock.patch.object(
            predict_video.cv2,
            "waitKey",
            side_effect=lambda _delay: next(keypresses),
        ), mock.patch.object(
            predict_video.cv2,
            "destroyWindow",
        ) as destroy_window:
            should_exit = predict_video.monitor_cameras_for_zone(
                args,
                object(),
                cameras,
                monitoring_zone,
                output_fn=output.append,
                clock=StepClock(),
            )

        self.assertTrue(should_exit)
        self.assertEqual(named_window.call_count, 1)
        destroy_window.assert_called_once_with(predict_video.LIVE_WINDOW_NAME)
        draw_polygons.assert_not_called()
        draw_points.assert_not_called()
        self.assertEqual(dashboard_frames[0].shape, (500, 800, 3))
        camera_rows = [line for line in output if line.startswith("Camera ")]
        self.assertEqual(len(camera_rows), 4)
        expected = {
            "Camera 1": "Count: 2 | Connected",
            "Camera 2": "Count: 1 | Connected",
            "Camera 3": "Count: 2 | Connected",
            "Camera 4": "Count: 1 | Connected",
        }
        for camera_id, expected_text in expected.items():
            row = next(line for line in camera_rows if line.startswith(camera_id + " |"))
            self.assertIn(expected_text, row)
        self.assertTrue(any("TOTAL CROWD COUNT: 6 PEOPLE" in line for line in output))

    def test_monitoring_zone_selection_lists_members_and_returns_group(self):
        zones = [{
            "id": "Zone 2",
            "name": "Reception and Corridors",
            "camera_ids": ["Camera 1", "Camera 2", "Camera 3", "Camera 4"],
        }]
        cameras = [
            {"camera_id": "Camera 1", "name": "Main Entrance"},
            {"camera_id": "Camera 2", "name": "Reception"},
            {"camera_id": "Camera 3", "name": "Corridor"},
            {"camera_id": "Camera 4", "name": "Exit"},
        ]
        output = []

        selected = predict_video.select_monitoring_zone(
            zones,
            cameras,
            input_func=lambda _prompt: "1",
            output_fn=output.append,
        )

        self.assertEqual(selected, zones[0])
        self.assertTrue(any("Zone 2 - Reception and Corridors" in line for line in output))
        self.assertTrue(any("Main Entrance (Camera 1)" in line for line in output))

    def test_dashboard_close_does_not_change_zone_annotation_files(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        existing_zone = zone(
            "Entry",
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        )
        config = camera_zone_config("Camera 1", [existing_zone])
        reader = ScriptedReader(frame)
        camera = {
            "camera_id": "Camera 1",
            "name": "Entrance",
            "rtsp_url": "rtsp://camera.local/live",
            "zone_config": config,
        }
        args = SimpleNamespace(
            terminal_only=True,
            live_video=True,
            reconnect_interval=0,
            max_reconnect_attempts=1,
            open_timeout_ms=100,
            read_timeout_ms=100,
            report_interval=1,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
            marker_radius=2,
            show_video=False,
        )
        group = {"id": "Zone 1", "name": "Main Building", "camera_ids": ["Camera 1"]}
        answers = iter(["2", "1"])

        with mock.patch.object(
            predict_video,
            "ffmpeg_backend_available",
            return_value=True,
        ), mock.patch.object(
            predict_video,
            "select_monitoring_mode",
            return_value=True,
        ), mock.patch.object(
            predict_video,
            "validate_display_environment",
        ), mock.patch.object(
            predict_video,
            "LatestFrameReader",
            return_value=reader,
        ), mock.patch.object(
            predict_video,
            "monitor_cameras_for_zone",
            return_value=True,
        ) as monitor:
            predict_video.run_interactive_cameras(
                args,
                object(),
                [camera],
                input_func=lambda _prompt: next(answers),
                output_fn=lambda _message: None,
                monitoring_zones=[group],
            )

        self.assertTrue(reader.stopped)
        self.assertEqual(monitor.call_args.args[3], group)
        self.assertEqual(config["zones"][0], existing_zone)


if __name__ == "__main__":
    unittest.main()
