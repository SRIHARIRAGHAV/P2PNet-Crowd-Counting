"""Tests for monitoring configuration, RTSP readers, and zone occupancy."""

import datetime
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))

import predict_video
import run_monitor
from inference.zones import (
    camera_config_path,
    create_config,
    load_camera_config,
    save_camera_config,
)


def valid_config(checkpoint):
    return {
        "model": {"checkpoint": str(checkpoint), "device": "cpu"},
        "monitoring": {
            "report_interval": 5,
            "interactive_zones": True,
            "zone_config_dir": "configs/cameras",
            "terminal_only": True,
            "live_video": True,
        },
        "inference": {"threshold": 0.5, "frame_skip": 1},
        "monitoring_zones": [
            {
                "id": "Zone 1",
                "name": "Main Building",
                "camera_ids": ["Camera 1", "Camera 2"],
            }
        ],
        "cameras": [
            {
                "camera_id": "Camera 1",
                "name": "Main Entrance",
                "rtsp_url": "${CAMERA_1_RTSP_URL}",
                "enabled": True,
            },
            {
                "camera_id": "Camera 2",
                "name": "Reception",
                "rtsp_url": "${CAMERA_2_RTSP_URL}",
                "enabled": True,
            },
        ],
    }


def make_zone_config(camera_id, frame):
    config = create_config(camera_id, frame)
    config["zones"] = [
        {
            "name": "Entry",
            "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
            "capacity": 10,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.8},
        }
    ]
    return config


class StepClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        value = self.value
        self.value += 2.5
        return value


class FinishingReader:
    def __init__(self, sequence, frame):
        self.sequence = sequence
        self.frame = frame
        self.calls = 0

    def get_latest(self, _after_sequence, timeout=0):
        self.calls += 1
        if self.calls == 1:
            return self.sequence, self.frame, 0, "CONNECTED", False, None
        return (
            self.sequence,
            None,
            0,
            "DISCONNECTED",
            True,
            "camera unavailable",
        )


class RunMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "selected.pth"
        self.checkpoint.write_bytes(b"checkpoint")
        self.environment = {
            "CAMERA_1_RTSP_URL": "rtsp://operator:secret@camera-1.local/live",
            "CAMERA_2_RTSP_URL": "rtsp://operator:secret@camera-2.local/live",
            "CAMERA_3_RTSP_URL": "rtsp://operator:secret@camera-3.local/live",
            "CAMERA_4_RTSP_URL": "rtsp://operator:secret@camera-4.local/live",
        }

    def tearDown(self):
        self.temporary.cleanup()

    def write_config(self, config, name="monitoring.yaml"):
        path = self.root / name
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return path

    def test_yaml_loading_resolves_urls_and_keeps_multiple_enabled_cameras(self):
        path = self.write_config(valid_config(self.checkpoint))

        config = run_monitor.load_monitoring_config(path, self.environment)

        self.assertEqual(config["monitoring"]["report_interval"], 5.0)
        self.assertEqual(config["inference"]["frame_skip"], 1)
        self.assertEqual(config["inference"]["max_long_edge"], 1024)
        self.assertEqual(config["inference"]["cpu_threads"], 2)
        self.assertEqual(config["inference"]["cpu_interop_threads"], 1)
        self.assertEqual(config["inference"]["opencv_threads"], 1)
        self.assertFalse(config["inference"]["channels_last"])
        self.assertEqual(
            [camera["camera_id"] for camera in config["cameras"]],
            ["Camera 1", "Camera 2"],
        )
        self.assertEqual(
            config["cameras"][0]["rtsp_url"],
            self.environment["CAMERA_1_RTSP_URL"],
        )

    def test_missing_configuration_is_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "configuration file"):
            run_monitor.load_monitoring_config(
                self.root / "missing.yaml",
                self.environment,
            )

    def test_missing_checkpoint_is_reported_without_using_another_weight(self):
        config_data = valid_config(self.root / "missing-checkpoint.pth")
        path = self.write_config(config_data)

        with self.assertRaisesRegex(FileNotFoundError, "Selected P2PNet checkpoint"):
            run_monitor.load_monitoring_config(path, self.environment)

    def test_missing_rtsp_environment_variable_is_clear_and_does_not_log_password(self):
        path = self.write_config(valid_config(self.checkpoint))

        with self.assertRaisesRegex(ValueError, "CAMERA_1_RTSP_URL") as error:
            run_monitor.load_monitoring_config(path, {})

        self.assertNotIn("secret", str(error.exception))

    def test_literal_camera_url_is_rejected_without_echoing_credentials(self):
        config_data = valid_config(self.checkpoint)
        config_data["cameras"][0]["rtsp_url"] = (
            "rtsp://operator:do-not-print@camera.local/live"
        )
        path = self.write_config(config_data)

        with self.assertRaisesRegex(ValueError, "placeholder") as error:
            run_monitor.load_monitoring_config(path, self.environment)

        self.assertNotIn("do-not-print", str(error.exception))

    def test_enabled_camera_must_have_a_nonempty_rtsp_reference(self):
        config_data = valid_config(self.checkpoint)
        config_data["cameras"][0]["rtsp_url"] = ""
        path = self.write_config(config_data)

        with self.assertRaisesRegex(ValueError, "requires an RTSP URL"):
            run_monitor.load_monitoring_config(path, self.environment)

    def test_disabled_cameras_are_not_resolved_or_passed_to_the_application(self):
        config_data = valid_config(self.checkpoint)
        config_data["cameras"][1]["enabled"] = False
        path = self.write_config(config_data)
        zone_config = make_zone_config("Camera 1", np.zeros((100, 100, 3), dtype=np.uint8))
        checkpoint_override = self.root / "override.pth"
        checkpoint_override.write_bytes(b"fine-tuned checkpoint")

        with mock.patch.dict(os.environ, self.environment), mock.patch.object(
            run_monitor,
            "load_camera_config",
            return_value=zone_config,
        ), mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ) as model_loader, mock.patch.object(
            predict_video,
            "run_interactive_cameras",
        ) as application, mock.patch.object(
            predict_video.torch,
            "set_num_threads",
        ), mock.patch.object(
            predict_video.torch,
            "set_num_interop_threads",
        ), mock.patch.object(
            predict_video.cv2,
            "setNumThreads",
        ):
            run_monitor.main([
                "--config",
                str(path),
                "--checkpoint",
                str(checkpoint_override),
            ])

        self.assertEqual(
            model_loader.call_args.args[0],
            checkpoint_override.resolve(),
        )
        passed_cameras = application.call_args.args[2]
        self.assertEqual([camera["camera_id"] for camera in passed_cameras], ["Camera 1"])

    def test_default_yaml_selects_the_configured_finetuned_checkpoint(self):
        config = run_monitor.load_monitoring_config(
            run_monitor.DEFAULT_CONFIG,
            self.environment,
        )

        self.assertEqual(
            config["model"]["checkpoint"],
            MODEL_ROOT
            / "outputs"
            / "finetuning_jhu"
            / "run02"
            / "checkpoints"
            / "best_mae.pth",
        )

    def test_command_line_checkpoint_overrides_configured_finetuned_checkpoint(self):
        selected_checkpoint = self.root / "user-selected.pth"
        selected_checkpoint.write_bytes(b"selected checkpoint")
        path = self.write_config(valid_config(self.checkpoint))

        config = run_monitor.load_monitoring_config(
            path,
            self.environment,
            checkpoint_override=selected_checkpoint,
        )

        self.assertEqual(config["model"]["checkpoint"], selected_checkpoint.resolve())

    def test_existing_camera_zone_json_format_remains_compatible(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = make_zone_config("Camera 1", frame)
        zone_directory = self.root / "zones"
        save_camera_config(zone_directory, config)

        loaded = load_camera_config(zone_directory, "Camera 1")

        self.assertEqual(loaded["zones"][0]["name"], "Entry")
        self.assertEqual(loaded["camera_id"], "Camera 1")

    def test_zone_loader_reports_exact_files_available_cameras_and_zones(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        cameras = [
            {"camera_id": "Camera 1", "name": "Main Entrance"},
            {"camera_id": "Camera 2", "name": "Reception"},
        ]
        zone_directory = self.root / "zones"
        for camera in cameras:
            save_camera_config(
                zone_directory,
                make_zone_config(camera["camera_id"], frame),
            )
        output = []

        loaded = run_monitor.load_camera_zone_configs(
            cameras,
            zone_directory,
            output_fn=output.append,
        )

        self.assertEqual(len(loaded), 2)
        self.assertTrue(
            any(
                str(camera_config_path(zone_directory, "Camera 1").resolve())
                in line
                for line in output
            )
        )
        self.assertTrue(any("Main Entrance' (Camera 1)" in line for line in output))
        self.assertTrue(any("Configured zones: Entry" in line for line in output))

    def test_missing_zone_configuration_warns_without_blocking_camera_loading(self):
        zone_directory = self.root / "missing-zones"
        camera = {"camera_id": "Lobby west", "name": "West lobby"}
        output = []

        loaded = run_monitor.load_camera_zone_configs(
            [camera],
            zone_directory,
            output_fn=output.append,
        )

        self.assertEqual(len(loaded), 1)
        self.assertIsNone(loaded[0]["zone_config"])
        self.assertTrue(any("annotate_zones.py" in line for line in output))
        self.assertFalse(zone_directory.exists())

    def test_monitoring_zone_members_must_reference_unique_known_cameras(self):
        config_data = valid_config(self.checkpoint)
        config_data["monitoring_zones"][0]["camera_ids"] = [
            "Camera 1",
            "Unknown Camera",
        ]
        path = self.write_config(config_data)
        with self.assertRaisesRegex(ValueError, "references unknown camera"):
            run_monitor.load_monitoring_config(path, self.environment)

        config_data["monitoring_zones"][0]["camera_ids"] = [
            "Camera 1",
            "Camera 1",
        ]
        path = self.write_config(config_data)
        with self.assertRaisesRegex(ValueError, "repeats camera"):
            run_monitor.load_monitoring_config(path, self.environment)

    def test_monitoring_zone_ids_must_be_unique(self):
        config_data = valid_config(self.checkpoint)
        config_data["monitoring_zones"].append({
            "id": "Zone 1",
            "name": "Another Building",
            "camera_ids": ["Camera 2"],
        })
        path = self.write_config(config_data)
        with self.assertRaisesRegex(ValueError, "identifier.*duplicated"):
            run_monitor.load_monitoring_config(path, self.environment)

    def test_mode_menu_supports_configured_terminal_and_live_video_options(self):
        output = []
        self.assertFalse(
            predict_video.select_monitoring_mode(
                input_func=lambda _prompt: "1",
                output_fn=output.append,
                terminal_only=True,
                live_video=False,
            )
        )
        self.assertIsNone(
            predict_video.select_monitoring_mode(
                input_func=lambda _prompt: "2",
                output_fn=lambda _message: None,
                terminal_only=True,
                live_video=False,
            )
        )
        self.assertTrue(
            predict_video.select_monitoring_mode(
                input_func=lambda _prompt: "1",
                output_fn=lambda _message: None,
                terminal_only=False,
                live_video=True,
            )
        )
        self.assertIsNone(
            predict_video.select_monitoring_mode(
                input_func=lambda _prompt: "q",
                output_fn=lambda _message: None,
            )
        )
        self.assertIn("1. Terminal Monitoring Only", output)

    def test_multi_camera_terminal_and_live_monitoring_keep_independent_counts(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        points = np.asarray([[25.0, 50.0]], dtype=np.float32)

        for show_video in (False, True):
            with self.subTest(show_video=show_video):
                cameras = []
                for camera_id, sequence in (
                    ("Camera 1", 2),
                    ("Camera 2", 7),
                    ("Camera 3", 9),
                ):
                    camera_config = make_zone_config(camera_id, frame)
                    if camera_id == "Camera 2":
                        camera_config["zones"][0]["polygon"] = [
                            [0.5, 0.0],
                            [1.0, 0.0],
                            [1.0, 1.0],
                            [0.5, 1.0],
                        ]
                    elif camera_id == "Camera 3":
                        camera_config["zones"][0]["polygon"] = [
                            [0.2, 0.0],
                            [0.8, 0.0],
                            [0.8, 1.0],
                            [0.2, 1.0],
                        ]
                    cameras.append({
                        "camera_id": camera_id,
                        "name": f"Display {camera_id}",
                        "zone_config": camera_config,
                        "reader": FinishingReader(sequence, frame.copy()),
                        "sequence": 0,
                    })
                args = SimpleNamespace(
                    show_video=show_video,
                    report_interval=1,
                    frame_skip=1,
                    threshold=0.5,
                    max_long_edge=128,
                    marker_radius=2,
                )
                output = []
                patches = [
                    mock.patch.object(
                        predict_video,
                        "prepare_and_infer",
                        return_value=(points, 0, 0, 0),
                    ),
                    mock.patch.object(
                        predict_video,
                        "warn_if_camera_frame_changed",
                    ),
                ]
                if show_video:
                    patches.extend([
                        mock.patch.object(predict_video.cv2, "namedWindow"),
                        mock.patch.object(predict_video.cv2, "imshow"),
                        mock.patch.object(
                            predict_video.cv2,
                            "waitKey",
                            return_value=-1,
                        ),
                        mock.patch.object(predict_video.cv2, "destroyWindow"),
                    ])
                with patches[0], patches[1]:
                    if show_video:
                        with patches[2], patches[3], patches[4], patches[5]:
                            predict_video.monitor_cameras_for_zone(
                                args,
                                object(),
                                cameras,
                                "Entry",
                                output_fn=output.append,
                                clock=StepClock(),
                                wall_clock=lambda: datetime.datetime(
                                    2026, 12, 4, 12, 20, 0
                                ),
                            )
                    else:
                        predict_video.monitor_cameras_for_zone(
                            args,
                            object(),
                            cameras,
                            "Entry",
                            output_fn=output.append,
                            clock=StepClock(),
                            wall_clock=lambda: datetime.datetime(
                                2026, 12, 4, 12, 20, 0
                            ),
                        )

                records = [line for line in output if line.startswith("Camera ")]
                camera_rows = {
                    camera_id: [
                        line
                        for line in records
                        if line.startswith(camera_id + " |")
                    ][-1]
                    for camera_id in ("Camera 1", "Camera 2", "Camera 3")
                }
                self.assertIn("Display Camera 1", camera_rows["Camera 1"])
                self.assertIn("Count: 1 | Disconnected", camera_rows["Camera 1"])
                self.assertIn("Count: 0 | Disconnected", camera_rows["Camera 2"])
                self.assertIn("Count: 1 | Disconnected", camera_rows["Camera 3"])
                self.assertIn("TOTAL ZONE OCCUPANCY: 2 PEOPLE", output)

    def test_disconnected_camera_does_not_stop_healthy_camera_inference(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = make_zone_config("healthy", frame)

        class HealthyReader:
            def __init__(self):
                self.calls = 0

            def get_latest(self, _after_sequence, timeout=0):
                self.calls += 1
                if self.calls <= 2:
                    return self.calls, frame.copy(), 0, "CONNECTED", False, None
                return (
                    self.calls - 1,
                    None,
                    0,
                    "DISCONNECTED",
                    True,
                    "camera unavailable",
                )

        cameras = [
            {
                "camera_id": "broken",
                "name": "Broken",
                "zone_config": make_zone_config("broken", frame),
                "reader": FinishingReader(0, None),
                "sequence": 0,
            },
            {
                "camera_id": "healthy",
                "name": "Healthy",
                "zone_config": config,
                "reader": HealthyReader(),
                "sequence": 0,
            },
        ]
        args = SimpleNamespace(
            show_video=False,
            report_interval=1,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
        )
        inferred_cameras = []

        with mock.patch.object(
            predict_video,
            "prepare_and_infer",
            side_effect=lambda image, *_args: (
                inferred_cameras.append(image) or np.asarray([[25.0, 50.0]]),
                0,
                0,
                0,
            ),
        ), mock.patch.object(predict_video, "warn_if_camera_frame_changed"):
            should_exit = predict_video.monitor_cameras_for_zone(
                args,
                object(),
                cameras,
                "Entry",
                output_fn=lambda _message: None,
                clock=StepClock(),
            )

        self.assertTrue(should_exit)
        self.assertEqual(len(inferred_cameras), 2)

    def test_selecting_a_logical_zone_passes_every_matching_camera(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        cameras = [
            {
                "camera_id": f"Camera {index}",
                "name": f"Display {index}",
                "rtsp_url": f"rtsp://camera-{index}.local/live",
                "zone_config": make_zone_config(f"Camera {index}", frame),
            }
            for index in range(1, 4)
        ]
        readers = [mock.Mock() for _ in cameras]
        for reader in readers:
            reader.stop.return_value = True
        args = SimpleNamespace(
            terminal_only=True,
            live_video=True,
            reconnect_interval=0,
            max_reconnect_attempts=1,
            open_timeout_ms=100,
            read_timeout_ms=100,
            show_video=False,
        )
        output = []

        with mock.patch.object(
            predict_video,
            "ffmpeg_backend_available",
            return_value=True,
        ), mock.patch.object(
            predict_video,
            "LatestFrameReader",
            side_effect=readers,
        ) as reader_factory, mock.patch.object(
            predict_video,
            "select_monitoring_mode",
            return_value=False,
        ), mock.patch.object(
            predict_video,
            "monitor_cameras_for_zone",
            return_value=True,
        ) as monitor:
            predict_video.run_interactive_cameras(
                args,
                object(),
                cameras,
                input_func=lambda _prompt: "1",
                output_fn=output.append,
            )

        self.assertEqual(reader_factory.call_count, 3)
        self.assertEqual(
            [camera["camera_id"] for camera in monitor.call_args.args[2]],
            ["Camera 1", "Camera 2", "Camera 3"],
        )
        self.assertTrue(all(reader.start.called for reader in readers))
        self.assertTrue(all(reader.stop.called for reader in readers))

    def test_multi_camera_reports_are_five_seconds_apart(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = make_zone_config("Camera 1", frame)

        class Reader:
            def __init__(self):
                self.sequence = 0

            def get_latest(self, _after_sequence, timeout=0):
                self.sequence += 1
                if self.sequence <= 3:
                    return (
                        self.sequence,
                        frame.copy(),
                        0,
                        "CONNECTED",
                        False,
                        None,
                    )
                return (
                    self.sequence - 1,
                    None,
                    0,
                    "DISCONNECTED",
                    True,
                    "stream ended",
                )

        clock = StepClock()

        camera = {
            "camera_id": "Camera 1",
            "name": "Entrance",
            "zone_config": config,
            "reader": Reader(),
            "sequence": 0,
        }
        args = SimpleNamespace(
            show_video=False,
            report_interval=5,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
        )
        output = []
        report_times = []
        emit_rows = predict_video._emit_monitor_table_rows

        def capture_report_times(output_fn, rows, previous_row_count):
            report_times.append(clock.value)
            emit_rows(output_fn, rows, previous_row_count)

        with mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(np.asarray([[25.0, 50.0]]), 0, 0, 0),
        ), mock.patch.object(
            predict_video,
            "warn_if_camera_frame_changed",
        ), mock.patch.object(
            predict_video,
            "_emit_monitor_table_rows",
            side_effect=capture_report_times,
        ):
            predict_video.monitor_cameras_for_zone(
                args,
                object(),
                [camera],
                "Entry",
                output_fn=output.append,
                clock=clock,
            )

        self.assertGreaterEqual(len(report_times), 2)
        self.assertTrue(
            all(
                second - first == 5
                for first, second in zip(report_times, report_times[1:])
            )
        )

    def test_ctrl_c_returns_to_zone_selection_and_switches_zone_without_reopening_reader(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        zone_config = make_zone_config("Camera 1", frame)
        zone_config["zones"].append({
            "name": "Queue",
            "polygon": [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
            "capacity": 10,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.8},
        })

        class InterruptThenFinishReader:
            def __init__(self, *_args, **_kwargs):
                self.calls = 0
                self.start_calls = 0
                self.stop_calls = 0

            def start(self):
                self.start_calls += 1

            def stop(self):
                self.stop_calls += 1
                return True

            def get_latest(self, _after_sequence, timeout=0):
                self.calls += 1
                if self.calls == 1:
                    raise KeyboardInterrupt
                if self.calls == 2:
                    return 1, frame.copy(), 0, "CONNECTED", False, None
                return 1, None, 0, "DISCONNECTED", True, "stream ended"

        reader = InterruptThenFinishReader()
        camera = {
            "camera_id": "Camera 1",
            "name": "Entrance",
            "rtsp_url": "rtsp://camera.local/live",
            "zone_config": zone_config,
        }
        args = SimpleNamespace(
            terminal_only=True,
            live_video=True,
            reconnect_interval=0,
            max_reconnect_attempts=1,
            open_timeout_ms=100,
            read_timeout_ms=100,
            report_interval=5,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
            marker_radius=2,
            show_video=False,
        )
        answers = iter(["1", "1", "2"])
        output = []

        with mock.patch.object(
            predict_video,
            "ffmpeg_backend_available",
            return_value=True,
        ), mock.patch.object(
            predict_video,
            "LatestFrameReader",
            return_value=reader,
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(np.asarray([[75.0, 50.0]]), 0, 0, 0),
        ), mock.patch.object(
            predict_video,
            "warn_if_camera_frame_changed",
        ), mock.patch.object(predict_video.cv2, "destroyAllWindows"):
            predict_video.run_interactive_cameras(
                args,
                object(),
                [camera],
                input_func=lambda _prompt: next(answers),
                output_fn=output.append,
            )

        self.assertEqual(reader.start_calls, 1)
        self.assertEqual(reader.stop_calls, 1)
        self.assertTrue(
            any("Stopped monitoring zone 'Entry'." in line for line in output)
        )
        self.assertTrue(
            any("Selected Zone: Zone 2 - Queue" in line for line in output)
        )

    def test_live_video_q_exits_zone_monitoring(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        camera = {
            "camera_id": "Camera 1",
            "name": "Entrance",
            "zone_config": make_zone_config("Camera 1", frame),
            "reader": FinishingReader(1, frame),
            "sequence": 0,
        }
        args = SimpleNamespace(
            show_video=True,
            report_interval=5,
            frame_skip=1,
            threshold=0.5,
            max_long_edge=128,
            marker_radius=2,
        )

        with mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(np.asarray([[25.0, 50.0]]), 0, 0, 0),
        ), mock.patch.object(
            predict_video,
            "warn_if_camera_frame_changed",
        ), mock.patch.object(
            predict_video,
            "draw_head_points",
        ), mock.patch.object(
            predict_video,
            "draw_zone_overlay",
        ), mock.patch.object(
            predict_video.cv2,
            "namedWindow",
        ), mock.patch.object(
            predict_video.cv2,
            "imshow",
        ), mock.patch.object(
            predict_video.cv2,
            "waitKey",
            return_value=ord("q"),
        ), mock.patch.object(
            predict_video.cv2,
            "destroyWindow",
        ) as destroy_window:
            should_exit = predict_video.monitor_cameras_for_zone(
                args,
                object(),
                [camera],
                "Entry",
                output_fn=lambda _message: None,
            )

        self.assertTrue(should_exit)
        destroy_window.assert_called_once()


if __name__ == "__main__":
    unittest.main()
