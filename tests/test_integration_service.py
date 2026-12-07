"""Focused tests for the frame-based dashboard service contract.

Mocks isolate model loading and inference so no GPU or camera is required.
"""

import json
import logging
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import predict_video
from inference.zones import camera_config_path, create_config, save_camera_config
from integration import CrowdCountingService, ServiceClosedError
from integration.exceptions import ServiceInitializationError


def camera_zone(camera_id, zone_name, polygon):
    config = create_config(camera_id, np.zeros((24, 32, 3), dtype=np.uint8))
    config["zones"] = [{
        "name": zone_name,
        "polygon": polygon,
        "capacity": 10,
        "category": None,
        "thresholds": {"low_max": 0.5, "medium_max": 0.8},
    }]
    return config


class CrowdCountingServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "model.pth"
        self.checkpoint.write_bytes(b"mock-checkpoint")
        self.zone_directory = self.root / "camera-zones"
        self.frame = np.zeros((24, 32, 3), dtype=np.uint8)
        config = {
            "mode": "live",
            "output_dir": str(self.root / "outputs"),
            "model": {"checkpoint": str(self.checkpoint), "device": "cpu"},
            "monitoring": {
                "report_interval": 5,
                "interactive_zones": True,
                "zone_config_dir": str(self.zone_directory),
                "selected_zone": "Building",
                "display": False,
                "terminal_only": True,
                "live_video": True,
            },
            "inference": {"threshold": 0.5, "frame_skip": 1},
            "monitoring_zones": [
                {
                    "id": "Building",
                    "name": "Building",
                    "camera_ids": ["Camera A", "Camera B"],
                }
            ],
            "cameras": [
                {
                    "camera_id": "Camera A",
                    "name": "Entrance",
                    "rtsp_url": "${CAMERA_A_RTSP_URL}",
                    "enabled": True,
                },
                {
                    "camera_id": "Camera B",
                    "name": "Lobby",
                    "rtsp_url": "${CAMERA_B_RTSP_URL}",
                    "enabled": True,
                },
            ],
        }
        self.config_path = self.root / "monitoring.yaml"
        self.config_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        save_camera_config(
            self.zone_directory,
            camera_zone(
                "Camera A",
                "Entry",
                [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
            ),
        )
        save_camera_config(
            self.zone_directory,
            camera_zone(
                "Camera B",
                "Lobby",
                [[0.5, 0], [1, 0], [1, 1], [0.5, 1]],
            ),
        )

    def tearDown(self):
        self.temporary.cleanup()

    def service(self, **kwargs):
        return CrowdCountingService(self.config_path, **kwargs)

    def test_initialization_loads_one_model_and_reuses_it_for_frames(self):
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ) as model_loader, mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(np.empty((0, 2)), 1.0, 0.1, 0.1),
        ):
            service = self.service()
            service.process_frame(self.frame, "Camera A")
            service.process_frame(self.frame, "Camera B")
            service.close()

        model_loader.assert_called_once()
        self.assertEqual(
            model_loader.call_args.kwargs["output_fn"].__self__,
            service.logger,
        )

    def test_result_is_json_serializable_and_contains_supported_zone_results(self):
        points = np.asarray([[4.0, 12.0], [26.0, 12.0]], dtype=np.float32)
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(points, 2.5, 0.2, 0.1),
        ):
            with self.service() as service:
                result = service.process_frame(
                    self.frame,
                    "Camera A",
                    "2026-12-07T10:00:00+05:30",
                )

        self.assertEqual(set(result), {
            "success",
            "camera_id",
            "timestamp",
            "crowd_count",
            "threshold",
            "processing_time_ms",
            "inference_time_ms",
            "zone_results",
            "zone_status",
            "status",
            "error",
        })
        self.assertEqual(result["camera_id"], "Camera A")
        self.assertEqual(result["timestamp"], "2026-12-07T04:30:00+00:00")
        self.assertEqual(result["crowd_count"], 2)
        self.assertEqual(result["zone_results"], [{"zone_name": "Entry", "count": 1}])
        self.assertEqual(result["zone_status"], "available")
        self.assertEqual(result["status"], "success")
        self.assertIsNone(result["error"])
        self.assertIsInstance(result["processing_time_ms"], float)
        json.dumps(result)

    def test_zero_zone_count_is_distinct_from_missing_zone_configuration(self):
        empty_points = np.empty((0, 2), dtype=np.float32)
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        config["cameras"].append({
            "camera_id": "Camera C",
            "name": "No polygons",
            "rtsp_url": "${CAMERA_C_RTSP_URL}",
            "enabled": True,
        })
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(empty_points, 1.0, 0.1, 0.1),
        ):
            service = self.service()
            configured = service.process_frame(self.frame, "Camera A")
            unconfigured = service.process_frame(self.frame, "Camera C")
            service.close()

        self.assertEqual(configured["zone_results"], [{"zone_name": "Entry", "count": 0}])
        self.assertEqual(configured["zone_status"], "available")
        self.assertIsNone(unconfigured["zone_results"])
        self.assertEqual(unconfigured["zone_status"], "unavailable")

    def test_process_frames_keeps_camera_specific_zone_assignments(self):
        points = np.asarray([[4.0, 12.0], [26.0, 12.0]], dtype=np.float32)
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(points, 1.0, 0.1, 0.1),
        ):
            service = self.service()
            results = service.process_frames({
                "Camera A": self.frame,
                "Camera B": self.frame,
            })
            service.close()

        self.assertEqual(results["Camera A"]["zone_results"], [
            {"zone_name": "Entry", "count": 1}
        ])
        self.assertEqual(results["Camera B"]["zone_results"], [
            {"zone_name": "Lobby", "count": 1}
        ])

    def test_invalid_frames_and_unknown_cameras_return_failure_not_zero_counts(self):
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(predict_video, "prepare_and_infer") as inference:
            service = self.service()
            invalid_frames = (
                np.zeros((12, 12), dtype=np.uint8),
                np.empty((0, 12, 3), dtype=np.uint8),
                np.zeros((12, 12, 3), dtype=np.float32),
                np.zeros((12, 12, 4), dtype=np.uint8),
            )
            invalid_results = [
                service.process_frame(frame, "Camera A")
                for frame in invalid_frames
            ]
            unknown = service.process_frame(self.frame, "Unknown Camera")
            service.close()

        self.assertTrue(all(not result["success"] for result in invalid_results))
        self.assertTrue(all(result["crowd_count"] is None for result in invalid_results))
        self.assertIn("height x width x 3", invalid_results[0]["error"])
        self.assertIn("empty", invalid_results[1]["error"])
        self.assertIn("uint8", invalid_results[2]["error"])
        self.assertIn("height x width x 3", invalid_results[3]["error"])
        self.assertFalse(unknown["success"])
        self.assertIsNone(unknown["crowd_count"])
        self.assertIn("Unknown camera ID", unknown["error"])
        inference.assert_not_called()

    def test_inference_failure_returns_error_without_a_fabricated_count(self):
        logger = mock.Mock(spec=logging.Logger)
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            side_effect=RuntimeError("model forward failed"),
        ):
            service = self.service(logger=logger)
            result = service.process_frame(self.frame, "Camera B")
            service.close()

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["crowd_count"])
        self.assertIn("model forward failed", result["error"])
        logger.warning.assert_called_once()

    def test_one_camera_inference_failure_does_not_block_another_camera(self):
        points = np.asarray([[4.0, 12.0]], dtype=np.float32)
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            side_effect=[
                RuntimeError("Camera A inference failed"),
                (points, 1.0, 0.1, 0.1),
            ],
        ):
            service = self.service()
            results = service.process_frames({
                "Camera A": self.frame,
                "Camera B": self.frame,
            })
            service.close()

        self.assertFalse(results["Camera A"]["success"])
        self.assertIsNone(results["Camera A"]["crowd_count"])
        self.assertTrue(results["Camera B"]["success"])
        self.assertEqual(results["Camera B"]["crowd_count"], 1)

    def test_concurrent_calls_are_serialized_around_shared_model(self):
        active = 0
        maximum_active = 0
        state_lock = threading.Lock()

        def inference(*_args):
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.03)
            with state_lock:
                active -= 1
            return np.empty((0, 2)), 1.0, 0.1, 0.1

        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            side_effect=inference,
        ):
            service = self.service()
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(
                    lambda camera_id: service.process_frame(self.frame, camera_id),
                    ("Camera A", "Camera B"),
                ))
            service.close()

        self.assertEqual(maximum_active, 1)
        self.assertTrue(all(result["success"] for result in results))

    def test_shutdown_is_idempotent_and_rejects_later_calls(self):
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ):
            service = self.service()
            service.close()
            service.close()
            with self.assertRaises(ServiceClosedError):
                service.process_frame(self.frame, "Camera A")
            with self.assertRaises(ServiceClosedError):
                service.__enter__()

    def test_missing_checkpoint_fails_initialization(self):
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        config["model"]["checkpoint"] = str(self.root / "missing.pth")
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with self.assertRaises(ServiceInitializationError):
            self.service()

    def test_invalid_configuration_path_fails_initialization(self):
        with self.assertRaises(ServiceInitializationError):
            CrowdCountingService(self.root / "missing.yaml")

    def test_checkpoint_loading_failure_is_reported_at_initialization(self):
        with mock.patch.object(
            predict_video,
            "load_model",
            side_effect=RuntimeError("checkpoint state is incompatible"),
        ):
            with self.assertRaisesRegex(ServiceInitializationError, "load"):
                self.service()

    def test_invalid_zone_assignment_keeps_actual_crowd_count(self):
        points = np.asarray([[4.0, 12.0]], dtype=np.float32)
        logger = mock.Mock(spec=logging.Logger)
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ), mock.patch.object(
            predict_video,
            "prepare_and_infer",
            return_value=(points, 1.0, 0.1, 0.1),
        ), mock.patch(
            "integration.crowd_counting_service.ZoneAssigner.assign",
            side_effect=ValueError("invalid zone result"),
        ):
            service = self.service(logger=logger)
            result = service.process_frame(self.frame, "Camera A")
            service.close()

        self.assertTrue(result["success"])
        self.assertEqual(result["crowd_count"], 1)
        self.assertIsNone(result["zone_results"])
        self.assertEqual(result["zone_status"], "invalid_result")
        logger.warning.assert_called_once()

    def test_invalid_timestamp_is_a_documented_input_error(self):
        with mock.patch.object(
            predict_video,
            "load_model",
            return_value=object(),
        ):
            service = self.service()
            with self.assertRaisesRegex(ValueError, "ISO-8601"):
                service.process_frame(self.frame, "Camera A", "not-a-timestamp")
            service.close()

    def test_standalone_cli_entry_points_remain_available(self):
        args = predict_video.parse_args([
            "--mode",
            "rtsp",
            "--no-display",
            "--camera-id",
            "Camera A",
        ])
        self.assertEqual(args.mode, "rtsp")
        self.assertEqual(args.camera_id, "Camera A")


if __name__ == "__main__":
    unittest.main()
