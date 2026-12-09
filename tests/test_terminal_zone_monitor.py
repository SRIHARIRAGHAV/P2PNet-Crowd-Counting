"""Tests for terminal and display zone-monitoring behavior."""

import datetime
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))

import predict_video
from inference.zones import camera_config_path, create_config, save_camera_config


def make_zone_config():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    config = create_config("Camera 1", frame)
    config["zones"] = [
        {
            "name": "West",
            "polygon": [[0.0, 0.0], [0.75, 0.0], [0.75, 1.0], [0.0, 1.0]],
            "capacity": 10,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.8},
        },
        {
            "name": "Reception",
            "polygon": [[0.25, 0.0], [1.0, 0.0], [1.0, 1.0], [0.25, 1.0]],
            "capacity": 10,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.8},
        },
        {
            "name": "East",
            "polygon": [[0.75, 0.0], [1.0, 0.0], [1.0, 1.0], [0.75, 1.0]],
            "capacity": 10,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.8},
        },
    ]
    return config


class SequenceReader:
    def __init__(self, frames):
        self.frames = list(frames)
        self.next_sequence = 1
        self.interrupt_sequences = {5, 7}

    def get_latest(self, after_sequence, timeout=0.1):
        if self.next_sequence in self.interrupt_sequences:
            self.interrupt_sequences.remove(self.next_sequence)
            raise KeyboardInterrupt
        if not self.frames:
            raise KeyboardInterrupt
        sequence = self.next_sequence
        frame = self.frames.pop(0)
        self.next_sequence += 1
        return sequence, frame, 0, "CONNECTED", False, None


class StepClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        current = self.value
        self.value += 2.5
        return current


class TerminalZoneMonitorTests(unittest.TestCase):
    def test_missing_direct_camera_zone_file_names_exact_path_and_annotation_action(self):
        with tempfile.TemporaryDirectory() as temporary:
            config_dir = Path(temporary) / "camera-zones"
            args = SimpleNamespace(
                camera_id="north entrance",
                mode="rtsp",
                input=Path("unused.mp4"),
                zone_config_dir=config_dir,
                interactive_zones=True,
            )
            expected_path = camera_config_path(config_dir, args.camera_id).resolve()

            with mock.patch("builtins.print"):
                with self.assertRaises(FileNotFoundError) as error:
                    predict_video.load_zone_config_for_source(
                        args,
                        "rtsp://camera.local/live",
                    )

        self.assertIn(str(expected_path), str(error.exception))
        self.assertIn("annotate_zones.py", str(error.exception))
        self.assertFalse(config_dir.exists())

    def test_direct_interactive_monitor_rejects_existing_empty_zone_configuration(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = create_config("north entrance", frame)
        with tempfile.TemporaryDirectory() as temporary:
            save_camera_config(temporary, config)
            args = SimpleNamespace(
                camera_id="north entrance",
                mode="rtsp",
                input=Path("unused.mp4"),
                zone_config_dir=Path(temporary),
                interactive_zones=True,
            )

            with mock.patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "contains no zones"):
                    predict_video.load_zone_config_for_source(
                        args,
                        "rtsp://camera.local/live",
                    )

    def test_interactive_mode_defaults_to_five_second_reports(self):
        args = predict_video.parse_args(
            ["--mode", "rtsp", "--interactive-zones", "--no-display"]
        )

        self.assertTrue(args.interactive_zones)
        self.assertEqual(args.report_interval, 5.0)

    def test_monitoring_mode_menu_selects_terminal_live_or_exit(self):
        output = []

        self.assertFalse(
            predict_video.select_monitoring_mode(
                input_func=lambda _prompt: "1",
                output_fn=output.append,
            )
        )
        self.assertTrue(
            predict_video.select_monitoring_mode(
                input_func=lambda _prompt: "2",
                output_fn=output.append,
            )
        )
        self.assertIsNone(
            predict_video.select_monitoring_mode(
                input_func=lambda _prompt: "3",
                output_fn=output.append,
            )
        )
        self.assertIn("Select Monitoring Mode:", output)
        self.assertIn("1. Terminal Monitoring Only", output)
        self.assertIn("2. Live Video + Terminal Monitoring", output)
        self.assertIn("3. Exit", output)

    def test_zone_menu_shows_configured_names_rejects_invalid_and_accepts_q(self):
        config = make_zone_config()
        output = []
        selections = iter(["", "4", "3"])

        selected = predict_video.select_zone(
            config,
            "Camera 1",
            input_func=lambda _prompt: next(selections),
            output_fn=output.append,
        )

        self.assertEqual(selected, 2)
        self.assertIn("1. West", output)
        self.assertIn("2. Reception", output)
        self.assertIn("3. East", output)
        self.assertEqual(
            sum("Invalid selection" in message for message in output),
            2,
        )
        self.assertIsNone(
            predict_video.select_zone(
                config,
                "Camera 1",
                input_func=lambda _prompt: "q",
                output_fn=lambda _message: None,
            )
        )

    def test_reports_interval_and_keeps_raw_crowd_counts_independent_of_zones(self):
        config = make_zone_config()
        args = SimpleNamespace(
            camera_id="Camera 1",
            report_interval=5.0,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
        )
        west_point = np.asarray([[10.0, 50.0]], dtype=np.float32)
        east_point = np.asarray([[90.0, 50.0]], dtype=np.float32)
        frames = [
            np.full((100, 100, 3), marker, dtype=np.uint8)
            for marker in (1, 1, 1, 1, 1, 3)
        ]
        reader = SequenceReader(frames)
        output = []

        def inference(frame, *_args):
            point = west_point if frame[0, 0, 0] == 1 else east_point
            return point, 0, 0, 0

        with mock.patch.object(predict_video, "prepare_and_infer", side_effect=inference), mock.patch.object(
            predict_video, "warn_if_camera_frame_changed"
        ):
            last_sequence, finished = predict_video.monitor_selected_zone(
                args,
                object(),
                reader,
                config,
                0,
                0,
                output_fn=output.append,
                clock=StepClock(),
                wall_clock=lambda: datetime.datetime(2026, 12, 4, 12, 20, 0),
            )
            self.assertFalse(finished)
            self.assertEqual(last_sequence, 4)
            self.assertEqual(
                predict_video.monitor_selected_zone(
                    args,
                    object(),
                    reader,
                    config,
                    2,
                    last_sequence,
                    output_fn=output.append,
                    clock=StepClock(),
                    wall_clock=lambda: datetime.datetime(2026, 12, 4, 12, 20, 0),
                ),
                (6, False),
            )

        records = [line for line in output if line.startswith("2026-")]
        self.assertEqual(len(records), 3)
        self.assertEqual(
            [
                record.partition("Camera 1")[2].split()[1]
                for record in records
            ],
            ["1", "1", "1"],
        )
        self.assertTrue(
            any("Stopped monitoring camera group 'West'." in line for line in output)
        )
        self.assertTrue(
            any("Stopped monitoring camera group 'East'." in line for line in output)
        )

    def test_live_video_does_not_render_zone_overlays_or_stale_detections(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = make_zone_config()
        args = SimpleNamespace(
            camera_id="Camera 1",
            report_interval=5.0,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
            marker_radius=2,
            show_video=True,
        )
        reader = SequenceReader([frame])
        reader.interrupt_sequences = {2}
        points = np.asarray([[10.0, 50.0]], dtype=np.float32)

        with mock.patch.object(
            predict_video, "prepare_and_infer", return_value=(points, 0, 0, 0)
        ), mock.patch.object(
            predict_video, "warn_if_camera_frame_changed"
        ), mock.patch.object(
            predict_video, "draw_head_points"
        ) as draw_points, mock.patch.object(
            predict_video, "draw_zone_overlay"
        ) as draw_zones, mock.patch.object(
            predict_video.cv2, "namedWindow"
        ) as named_window, mock.patch.object(
            predict_video.cv2, "imshow"
        ) as imshow, mock.patch.object(
            predict_video.cv2, "waitKey", return_value=-1
        ) as wait_key, mock.patch.object(
            predict_video.cv2, "destroyWindow"
        ) as destroy_window:
            predict_video.monitor_selected_zone(
                args,
                object(),
                reader,
                config,
                0,
                0,
                output_fn=lambda _message: None,
                clock=StepClock(),
            )

        draw_points.assert_called_once()
        draw_zones.assert_not_called()
        named_window.assert_called_once()
        imshow.assert_called_once()
        wait_key.assert_called_once_with(1)
        destroy_window.assert_called_once_with(predict_video.LIVE_WINDOW_NAME)

        args.show_video = False
        reader = SequenceReader([frame])
        reader.interrupt_sequences = {2}
        with mock.patch.object(
            predict_video, "prepare_and_infer", return_value=(points, 0, 0, 0)
        ), mock.patch.object(
            predict_video, "warn_if_camera_frame_changed"
        ), mock.patch.object(
            predict_video.cv2, "namedWindow"
        ) as named_window, mock.patch.object(
            predict_video.cv2, "imshow"
        ) as imshow, mock.patch.object(
            predict_video.cv2, "waitKey"
        ) as wait_key:
            predict_video.monitor_selected_zone(
                args,
                object(),
                reader,
                config,
                0,
                0,
                output_fn=lambda _message: None,
                clock=StepClock(),
            )

        named_window.assert_not_called()
        imshow.assert_not_called()
        wait_key.assert_not_called()

    def test_application_reuses_reader_when_switching_zones_and_q_exits(self):
        config = make_zone_config()
        args = SimpleNamespace(
            zone_config=config,
            camera_id="Camera 1",
            reconnect_interval=0,
            max_reconnect_attempts=1,
            open_timeout_ms=100,
            read_timeout_ms=100,
            show_video=True,
        )
        model = object()
        reader = mock.Mock()
        reader.get_latest.return_value = (
            1,
            np.zeros((100, 100, 3), dtype=np.uint8),
            0,
            "CONNECTED",
            False,
            None,
        )
        output = []
        answers = iter(["1", "3", "q"])
        with mock.patch.object(predict_video, "ffmpeg_backend_available", return_value=True), mock.patch.object(
            predict_video, "LatestFrameReader", return_value=reader
        ) as reader_factory, mock.patch.object(
            predict_video.torch.cuda, "is_available", return_value=False
        ), mock.patch.object(
            predict_video.cv2, "destroyAllWindows"
        ) as destroy_all_windows, mock.patch.object(
            predict_video,
            "monitor_selected_zone",
            side_effect=[(1, False), (2, False)],
        ) as monitor:
            predict_video.run_interactive_rtsp(
                args,
                model,
                "rtsp://camera.local/live",
                input_func=lambda _prompt: next(answers),
                output_fn=output.append,
            )

        reader_factory.assert_called_once()
        reader.start.assert_called_once()
        reader.stop.assert_called_once()
        destroy_all_windows.assert_called_once()
        self.assertEqual(
            [call.args[4] for call in monitor.call_args_list],
            [0, 2],
        )
        self.assertTrue(
            all(call.args[1] is model for call in monitor.call_args_list)
        )
        self.assertIn("Application terminated.", output)


if __name__ == "__main__":
    unittest.main()
