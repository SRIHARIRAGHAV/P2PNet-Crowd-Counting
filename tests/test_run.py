"""Tests for single-command YAML selection and workflow configuration forwarding."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import predict_video
import run
import run_monitor


def configuration(root, mode="video"):
    checkpoint = root / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint")
    video_input = root / "input.mp4"
    video_input.write_bytes(b"video")
    return {
        "mode": mode,
        "output_dir": str(root / "outputs"),
        "model": {"checkpoint": str(checkpoint), "device": "cpu"},
        "monitoring": {
            "report_interval": 4,
            "interactive_zones": True,
            "zone_config_dir": str(root / "zones"),
            "selected_zone": "Zone A",
            "display": True,
            "terminal_only": True,
            "live_video": True,
        },
        "inference": {"threshold": 0.4, "frame_skip": 2},
        "video": {
            "input": str(video_input),
            "camera_id": "Camera A",
            "output": str(root / "outputs" / "annotated.mp4"),
            "csv_output": str(root / "outputs" / "counts.csv"),
            "display": False,
            "save_video": True,
            "save_csv": True,
        },
        "monitoring_zones": [
            {"id": "Zone A", "name": "Entry", "camera_ids": ["Camera A"]}
        ],
        "cameras": [
            {
                "camera_id": "Camera A",
                "name": "Entrance",
                "rtsp_url": "${CAMERA_A_RTSP_URL}",
                "enabled": True,
            }
        ],
    }


class SingleCommandLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write_config(self, value, name="monitoring.yaml"):
        path = self.root / name
        path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        return path

    def load_config(self, value, environment=None):
        path = self.write_config(value)
        return run_monitor.load_monitoring_config(
            path,
            environ=environment or {},
        )

    def test_yaml_loading_resolves_paths_and_video_options(self):
        value = configuration(self.root)

        config = self.load_config(value)

        self.assertEqual(config["mode"], "video")
        self.assertEqual(config["video"]["input"], self.root / "input.mp4")
        self.assertEqual(
            config["video"]["output"],
            self.root / "outputs" / "annotated.mp4",
        )
        self.assertFalse(config["video"]["display"])

    def test_missing_and_invalid_yaml_are_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "configuration file"):
            run_monitor.load_monitoring_config(self.root / "missing.yaml")

        path = self.root / "broken.yaml"
        path.write_text("mode: [video", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "parse monitoring YAML"):
            run_monitor.load_monitoring_config(path)

    def test_mode_validation_and_launcher_dispatch(self):
        value = configuration(self.root, mode="invalid")
        with self.assertRaisesRegex(ValueError, "mode must be either"):
            self.load_config(value)
        value["mode"] = ["video"]
        with self.assertRaisesRegex(ValueError, "mode must be either"):
            self.load_config(value)

        value["mode"] = "video"
        path = self.write_config(value)
        with mock.patch.object(run, "_run_video") as video, mock.patch.object(
            run, "_run_live"
        ) as live:
            run.main(["--config", str(path)])
        video.assert_called_once()
        live.assert_not_called()

        value["mode"] = "live"
        path = self.write_config(value)
        environment = {"CAMERA_A_RTSP_URL": "rtsp://operator:secret@camera/live"}
        with mock.patch.dict(os.environ, environment), mock.patch.object(
            run, "_run_video"
        ) as video, mock.patch.object(run, "_run_live") as live:
            run.main(["--config", str(path)])
        live.assert_called_once()
        video.assert_not_called()

    def test_missing_checkpoint_video_and_invalid_camera_id_are_rejected(self):
        value = configuration(self.root)
        value["model"]["checkpoint"] = str(self.root / "missing.pth")
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
            self.load_config(value)

        value = configuration(self.root)
        value["video"]["input"] = str(self.root / "missing.mp4")
        with self.assertRaisesRegex(FileNotFoundError, "Input video"):
            self.load_config(value)

        value = configuration(self.root)
        value["video"]["camera_id"] = "Unknown"
        with self.assertRaisesRegex(ValueError, "Invalid camera ID"):
            self.load_config(value)

    def test_video_workflow_forwards_yaml_settings_and_paths(self):
        value = configuration(self.root)
        value["video"]["save_video"] = False
        value["video"]["save_csv"] = False
        config = self.load_config(value)

        with mock.patch.object(run, "_validate_zone_config") as zone_check, mock.patch.object(
            predict_video,
            "main",
        ) as video_main:
            run._run_video(config)

        zone_check.assert_called_once_with(
            "Camera A",
            config["monitoring"]["zone_config_dir"],
        )
        forwarded = video_main.call_args.args[0]
        self.assertIn(str(self.root / "input.mp4"), forwarded)
        self.assertIn(str(self.root / "checkpoint.pth"), forwarded)
        self.assertIn(str(self.root / "outputs" / "annotated.mp4"), forwarded)
        self.assertIn(str(self.root / "outputs" / "counts.csv"), forwarded)
        self.assertIn("--camera-id", forwarded)
        self.assertIn("Camera A", forwarded)
        self.assertIn("--frame-skip", forwarded)
        self.assertIn("2", forwarded)
        self.assertIn("--no-display", forwarded)
        self.assertIn("--no-save-video", forwarded)
        self.assertIn("--no-save-csv", forwarded)

    def test_missing_camera_zone_configuration_is_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "Missing zone configuration"):
            run._validate_zone_config("Camera A", self.root / "missing-zones")

    def test_video_main_saves_configured_outputs_and_displays_annotated_frames(self):
        value = configuration(self.root)
        value["video"]["display"] = True
        path = self.write_config(value)
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        capture = mock.Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {
            predict_video.cv2.CAP_PROP_FPS: 10.0,
            predict_video.cv2.CAP_PROP_FRAME_WIDTH: 32,
            predict_video.cv2.CAP_PROP_FRAME_HEIGHT: 24,
            predict_video.cv2.CAP_PROP_FRAME_COUNT: 2,
        }[prop]
        capture.read.side_effect = [
            (True, frame.copy()),
            (True, frame.copy()),
            (False, None),
        ]
        video_writer = mock.Mock()
        video_writer.isOpened.return_value = True

        def create_writer(path, *_args):
            Path(path).touch()
            return video_writer

        class ResourceMonitor:
            def sample(self):
                return {
                    "cpu_percent": 1.0,
                    "memory_mb": 10.0,
                    "peak_memory_mb": 10.0,
                }

        zone_config_loader = lambda args, *_args: setattr(args, "zone_config", None)
        with mock.patch.object(
            run,
            "_validate_zone_config",
        ), mock.patch.object(
            predict_video,
            "load_zone_config_for_source",
            side_effect=zone_config_loader,
        ), mock.patch.object(
            predict_video,
            "validate_display_environment",
        ), mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(np.empty((0, 2)), 1.0, 0.1, 0.1),
        ), mock.patch.object(
            predict_video,
            "draw_overlay",
        ), mock.patch.object(
            predict_video,
            "ProcessResourceMonitor",
            ResourceMonitor,
        ), mock.patch.object(
            predict_video,
            "print_runtime_summary",
        ), mock.patch.object(
            predict_video,
            "print_device_summary",
        ), mock.patch.object(
            predict_video.torch,
            "set_num_interop_threads",
        ), mock.patch.object(
            predict_video.cv2,
            "VideoCapture",
            return_value=capture,
        ), mock.patch.object(
            predict_video.cv2,
            "VideoWriter",
            side_effect=create_writer,
        ), mock.patch.object(
            predict_video.cv2,
            "namedWindow",
        ) as named_window, mock.patch.object(
            predict_video.cv2,
            "imshow",
        ) as imshow, mock.patch.object(
            predict_video.cv2,
            "waitKey",
            return_value=-1,
        ), mock.patch.object(
            predict_video.cv2,
            "destroyAllWindows",
        ):
            run.main(["--config", str(path)])

        output_video = self.root / "outputs" / "annotated.mp4"
        output_csv = self.root / "outputs" / "counts.csv"
        self.assertTrue(output_video.is_file())
        self.assertTrue(output_csv.is_file())
        self.assertEqual(len(output_csv.read_text(encoding="utf-8").splitlines()), 2)
        self.assertEqual(video_writer.write.call_count, 2)
        self.assertEqual(named_window.call_count, 1)
        self.assertEqual(imshow.call_count, 2)

    def test_live_workflow_uses_selected_zone_and_dashboard_setting(self):
        value = configuration(self.root, mode="live")
        value["cameras"][0]["rtsp_url"] = "${CAMERA_A_RTSP_URL}"
        config = self.load_config(
            value,
            {"CAMERA_A_RTSP_URL": "rtsp://operator:secret@camera/live"},
        )
        config_path = self.root / "monitoring.yaml"

        with mock.patch.object(run, "_validate_zone_config") as zone_check, mock.patch.object(
            run_monitor,
            "main",
        ) as monitor_main:
            run._run_live(config, config_path)

        zone_check.assert_called_once_with(
            "Camera A",
            config["monitoring"]["zone_config_dir"],
        )
        forwarded = monitor_main.call_args.args[0]
        self.assertIn("--zone", forwarded)
        self.assertIn("Zone A", forwarded)
        self.assertIn("--display", forwarded)
        self.assertIn(str(config_path), forwarded)

    def test_missing_live_zone_selection_and_invalid_output_directory(self):
        value = configuration(self.root, mode="live")
        config = self.load_config(
            value,
            {"CAMERA_A_RTSP_URL": "rtsp://camera/live"},
        )
        config["monitoring"]["selected_zone"] = None
        with self.assertRaisesRegex(ValueError, "selected_zone is required"):
            run._run_live(config, self.root / "monitoring.yaml")

        blocked_output = self.root / "not-a-directory"
        blocked_output.write_text("file", encoding="utf-8")
        value["output_dir"] = str(blocked_output)
        with self.assertRaisesRegex(ValueError, "Output directory is not a directory"):
            self.load_config(value, {"CAMERA_A_RTSP_URL": "rtsp://camera/live"})

    def test_existing_advanced_cli_parsers_remain_available(self):
        args = predict_video.parse_args([
            "--mode",
            "rtsp",
            "--no-display",
            "--camera-id",
            "Camera A",
        ])
        self.assertEqual(args.mode, "rtsp")
        self.assertEqual(args.camera_id, "Camera A")
        monitor_args = run_monitor.build_parser().parse_args([
            "--config",
            str(self.root / "monitoring.yaml"),
            "--checkpoint",
            str(self.root / "checkpoint.pth"),
        ])
        self.assertEqual(monitor_args.checkpoint, self.root / "checkpoint.pth")


if __name__ == "__main__":
    unittest.main()
