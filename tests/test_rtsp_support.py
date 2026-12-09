"""Tests for RTSP capture, recording, display, and resource lifecycle behavior."""

import csv
import json
import os

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
from PIL import Image


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))

from predict_video import (
    LatestFrameReader,
    automatic_display_size,
    draw_head_points,
    fit_frame_to_display,
    ffmpeg_backend_available,
    load_model,
    map_points_to_display,
    prepare_and_infer,
    parse_args,
    resolve_device,
    resolve_rtsp_source,
    rtsp_output_paths,
    valid_prediction_points,
    validate_display_environment,
    run_rtsp,
)
from inference.performance import ProcessResourceMonitor, RollingPerformance
from inference.run_frames import image_tensor
from inference.zones import create_config
from models.p2pnet import AnchorPoints


class FakeCapture:
    def __init__(self, frames=(), opened=True, delay=0.0):
        self.frames = list(frames)
        self.opened = opened
        self.delay = delay
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, property_id):
        return 15.0

    def set(self, property_id, value):
        return True

    def read(self):
        if self.delay:
            time.sleep(self.delay)
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


class RtspSupportTests(unittest.TestCase):
    def test_preprocessing_matches_existing_normalization(self):
        pixels = np.arange(128 * 128 * 3, dtype=np.uint32)
        pixels = (pixels % 256).astype(np.uint8).reshape((128, 128, 3))
        image = Image.fromarray(pixels)

        old_array = np.asarray(image, dtype=np.float32).copy().transpose((2, 0, 1))
        old_tensor = torch.from_numpy(old_array).div_(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        expected = (old_tensor - mean) / std

        actual = image_tensor(image)

        self.assertTrue(actual.is_contiguous())
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6)

    def test_rolling_performance_uses_a_bounded_window(self):
        metrics = RollingPerformance(window_size=2)
        metrics.add(10, 100, 5, 200)
        metrics.add(20, 200, 10, 400)
        metrics.add(30, 300, 15, 600)

        snapshot = metrics.snapshot()

        self.assertEqual(snapshot["frames"], 2)
        self.assertEqual(snapshot["inference_ms"], 250)
        self.assertEqual(snapshot["inference_fps"], 4)
        self.assertEqual(snapshot["processing_fps"], 2)

    def test_process_resource_monitor_reports_cpu_and_memory(self):
        resources = ProcessResourceMonitor().sample()

        self.assertGreaterEqual(resources["cpu_percent"], 0)
        self.assertGreater(resources["memory_mb"], 0)
        self.assertGreaterEqual(
            resources["peak_memory_mb"],
            resources["memory_mb"],
        )

    def test_default_cpu_threads_and_video_skip_are_configurable(self):
        args = parse_args(["--device", "cpu", "--frame-skip", "2"])

        self.assertEqual(args.threads, 2)
        self.assertEqual(args.frame_skip, 2)
        self.assertEqual(args.marker_radius, 2)

    def test_marker_radius_can_be_configured(self):
        args = parse_args(["--marker-radius", "3"])
        self.assertEqual(args.marker_radius, 3)

    def test_example_configs_use_unthrottled_default_thread_selection(self):
        for config_name in ("video.example.json", "rtsp.example.json"):
            with self.subTest(config=config_name):
                args = parse_args(["--config", "configs/" + config_name])
                self.assertEqual(args.threads, 0)
                self.assertFalse(args.channels_last)

    def test_device_auto_uses_cuda_only_when_available(self):
        with mock.patch("predict_video.torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device("auto")), "cpu")

        with mock.patch(
            "predict_video.torch.cuda.is_available", return_value=True
        ), mock.patch(
            "predict_video.torch.cuda.current_device", return_value=0
        ), mock.patch(
            "predict_video.torch.cuda.device_count", return_value=1
        ):
            self.assertEqual(str(resolve_device("auto")), "cuda:0")
            self.assertEqual(str(resolve_device("cuda")), "cuda:0")
            self.assertEqual(str(resolve_device("cuda:0")), "cuda:0")

    def test_explicit_cuda_device_fails_when_unavailable(self):
        with mock.patch("predict_video.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                resolve_device("cuda")

    def test_checkpoint_is_loaded_on_cpu_before_model_device_transfer(self):
        model = torch.nn.Linear(2, 2)
        with mock.patch(
            "predict_video.build_model",
            return_value=model,
        ), mock.patch(
            "predict_video.torch.load",
            return_value=model.state_dict(),
        ) as load_checkpoint:
            loaded_model = load_model(Path("checkpoint.pth"), torch.device("cpu"))

        load_checkpoint.assert_called_once_with(
            "checkpoint.pth",
            map_location="cpu",
            weights_only=True,
        )
        self.assertEqual(next(loaded_model.parameters()).device.type, "cpu")

    def test_anchor_points_follow_input_device_even_when_cuda_is_available(self):
        image = torch.zeros(1, 3, 128, 128)
        anchor_points = AnchorPoints(pyramid_levels=[3], row=2, line=2)
        with mock.patch("models.p2pnet.torch.cuda.is_available", return_value=True):
            points = anchor_points(image)
        self.assertEqual(points.device, image.device)

    def test_rtsp_url_can_be_read_from_environment(self):
        variable = "P2PNET_TEST_RTSP_URL"
        previous = os.environ.get(variable)
        os.environ[variable] = "rtsp://camera-user:secret@camera.local:554/live"
        try:
            source = resolve_rtsp_source(
                type("Args", (), {"source": None, "source_env": variable})()
            )
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
        self.assertIn("secret@", source)

    def test_invalid_rtsp_urls_are_rejected(self):
        for source in (
            "http://camera.local/live",
            "rtsp:///live",
            "rtsp://camera.local:70000/live",
            "rtsp://camera.local:not-a-port/live",
        ):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    resolve_rtsp_source(
                        type("Args", (), {"source": source, "source_env": ""})()
                    )

    def test_percent_encoded_rtsp_credentials_are_accepted(self):
        source = "rtsp://camera-user:p%40ss%3Aword@camera.local:554/live"
        resolved = resolve_rtsp_source(
            type("Args", (), {"source": source, "source_env": ""})()
        )
        self.assertEqual(resolved, source)

    def test_display_preflight_requires_local_x_display(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch(
            "predict_video.cv2.currentUIFramework", return_value="QT"
        ):
            with self.assertRaisesRegex(RuntimeError, "DISPLAY is unset"):
                validate_display_environment()

    def test_display_preflight_accepts_gui_backend_and_display_variable(self):
        with mock.patch.dict(os.environ, {"DISPLAY": ":0"}, clear=True), mock.patch(
            "predict_video.cv2.currentUIFramework", return_value="QT"
        ):
            self.assertIsNone(validate_display_environment())

    def test_display_preflight_rejects_missing_opencv_gui_backend(self):
        with mock.patch.dict(os.environ, {"DISPLAY": ":0"}, clear=True), mock.patch(
            "predict_video.cv2.currentUIFramework", return_value=""
        ):
            with self.assertRaisesRegex(RuntimeError, "no active GUI backend"):
                validate_display_environment()

    def test_ffmpeg_backend_is_available_in_installed_opencv(self):
        self.assertTrue(ffmpeg_backend_available())

    def test_prepare_and_infer_keeps_model_and_input_on_cpu(self):
        class FixedPointModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, samples):
                self.assert_inference = torch.is_inference_mode_enabled()
                self.input_device = samples.device
                logits = torch.tensor(
                    [[[0.0, 5.0]]], device=samples.device, dtype=samples.dtype
                )
                points = torch.tensor(
                    [[[64.0, 32.0]]], device=samples.device, dtype=samples.dtype
                )
                return {"pred_logits": logits, "pred_points": points}

        model = FixedPointModel().eval()
        frame = np.zeros((128, 256, 3), dtype=np.uint8)
        points, inference_ms, preprocessing_ms, postprocessing_ms = prepare_and_infer(
            frame, model, threshold=0.5, max_long_edge=128
        )
        self.assertEqual(points.shape, (1, 2))
        np.testing.assert_allclose(points[0], [128.0, 64.0])
        self.assertTrue(model.assert_inference)
        self.assertEqual(model.input_device.type, "cpu")
        self.assertGreaterEqual(inference_ms, 0)
        self.assertGreaterEqual(preprocessing_ms, 0)
        self.assertGreaterEqual(postprocessing_ms, 0)

    def test_prepare_and_infer_times_model_forward_separately_from_postprocessing(self):
        class FixedPointModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, samples):
                time.sleep(0.02)
                return {
                    "pred_logits": torch.tensor(
                        [[[0.0, 5.0]]],
                        device=samples.device,
                        dtype=samples.dtype,
                    ),
                    "pred_points": torch.tensor(
                        [[[64.0, 16.0]]],
                        device=samples.device,
                        dtype=samples.dtype,
                    ),
                }

        class SlowPostprocessor:
            last_tracking_ms = 0.0

            def process(self, points, _scores, *_dimensions):
                time.sleep(0.06)
                return {"points": points}

        timings = {}
        _, inference_ms, _, postprocessing_ms = prepare_and_infer(
            np.zeros((128, 256, 3), dtype=np.uint8),
            FixedPointModel().eval(),
            threshold=0.5,
            max_long_edge=128,
            postprocessor=SlowPostprocessor(),
            stage_timings=timings,
        )

        self.assertLess(inference_ms, postprocessing_ms)
        self.assertEqual(timings["tracking_ms"], 0.0)
        self.assertGreater(timings["model_postprocessing_ms"], inference_ms)

    def test_inference_resize_preserves_aspect_ratio_and_stride_alignment(self):
        from inference.run_frames import resize_dimensions

        resized_width, resized_height = resize_dimensions(3840, 2160, 1024)

        self.assertEqual((resized_width, resized_height), (1024, 576))
        self.assertEqual(resized_width % 32, 0)
        self.assertEqual(resized_height % 32, 0)
        self.assertAlmostEqual(
            resized_width / resized_height,
            3840 / 2160,
            places=3,
        )

    def test_existing_rtsp_results_get_unique_paths_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "rtsp"
            output_dir.mkdir()
            csv_path = output_dir / "rtsp_frame_counts.csv"
            summary_path = output_dir / "rtsp_video_summary.json"
            video_path = output_dir / "rtsp_crowd_count_output.mp4"
            csv_path.write_text("existing csv", encoding="utf-8")
            summary_path.write_text("existing summary", encoding="utf-8")
            video_path.write_bytes(b"existing video")

            first_paths = rtsp_output_paths(output_dir, video_path, overwrite=False)
            self.assertTrue(all(path is not None for path in first_paths))
            self.assertNotEqual(first_paths, (csv_path, summary_path, video_path))
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "existing csv")
            self.assertEqual(
                summary_path.read_text(encoding="utf-8"),
                "existing summary",
            )
            self.assertEqual(video_path.read_bytes(), b"existing video")

            first_paths[0].touch()
            first_paths[1].touch()
            first_paths[2].touch()
            second_paths = rtsp_output_paths(output_dir, video_path, overwrite=False)
            self.assertNotEqual(first_paths, second_paths)

    def test_display_fit_preserves_full_frame_and_point_mapping(self):
        cases = (
            (1920, 1080, (1280, 720)),
            (1280, 720, (1000, 1000)),
            (2560, 1440, (800, 600)),
            (3840, 2160, (1280, 720)),
            (720, 1280, (1280, 720)),
        )
        for width, height, display_size in cases:
            with self.subTest(source=(width, height), display=display_size):
                frame = np.full((height, width, 3), 180, dtype=np.uint8)
                display, transform = fit_frame_to_display(frame, display_size)
                (
                    scale_x,
                    scale_y,
                    offset_x,
                    offset_y,
                    resized_width,
                    resized_height,
                ) = transform
                self.assertEqual(
                    display.shape[:2],
                    (display_size[1], display_size[0]),
                )
                self.assertEqual(
                    tuple(display[offset_y, offset_x]),
                    (180, 180, 180),
                )
                self.assertEqual(
                    tuple(
                        display[
                            offset_y + resized_height - 1,
                            offset_x + resized_width - 1,
                        ]
                    ),
                    (180, 180, 180),
                )
                self.assertAlmostEqual(
                    resized_width / resized_height,
                    width / height,
                    delta=0.005,
                )

                source_points = np.array(
                    [[0, 0], [width - 1, height - 1], [width / 2, height / 2]],
                    dtype=np.float32,
                )
                mapped_points = map_points_to_display(source_points, transform)
                self.assertEqual(len(mapped_points), len(source_points))
                self.assertTrue(np.all(mapped_points[:, 0] >= offset_x))
                self.assertTrue(
                    np.all(mapped_points[:, 0] < offset_x + resized_width)
                )
                self.assertTrue(np.all(mapped_points[:, 1] >= offset_y))
                self.assertTrue(
                    np.all(mapped_points[:, 1] < offset_y + resized_height)
                )
                marked_display = display.copy()
                draw_head_points(marked_display, mapped_points)
                for x, y in mapped_points:
                    self.assertTrue(
                        np.array_equal(
                            marked_display[round(float(y)), round(float(x))],
                            [0, 0, 255],
                        )
                    )

    def test_head_markers_are_small_outlined_centered_and_resolution_scaled(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, 960:] = 255
        points = np.asarray([[480.0, 540.0], [1440.0, 540.0]], dtype=np.float32)
        draw_head_points(frame, points)

        for x, y in points:
            center_x, center_y = int(x), int(y)
            self.assertTrue(
                np.array_equal(frame[center_y, center_x], [0, 0, 255])
            )
            radius = 2
            red_pixels = np.all(frame == [0, 0, 255], axis=2)
            local_red = red_pixels[
                center_y - 4:center_y + 5,
                center_x - 4:center_x + 5,
            ]
            self.assertGreaterEqual(int(local_red.sum()), 9)
            self.assertLessEqual(int(local_red.sum()), 13)
            outer_ring = frame[
                center_y - 3:center_y + 4,
                center_x - 3:center_x + 4,
            ]
            self.assertTrue(np.any(np.all(outer_ring == [255, 255, 255], axis=2)))
            if x > 960:
                dark_outline = frame[
                    center_y - 4:center_y + 5,
                    center_x - 4:center_x + 5,
                ]
                self.assertTrue(np.any(np.all(dark_outline == [0, 0, 0], axis=2)))
            self.assertLessEqual(radius, 3)

        standard = np.zeros((1080, 1920, 3), dtype=np.uint8)
        enlarged = np.zeros((2160, 3840, 3), dtype=np.uint8)
        draw_head_points(standard, [[500, 500]], marker_radius=3)
        draw_head_points(enlarged, [[1000, 1000]], marker_radius=3)
        standard_red = np.all(standard == [0, 0, 255], axis=2)
        enlarged_red = np.all(enlarged == [0, 0, 255], axis=2)
        self.assertEqual(int(standard_red.sum()), 29)
        self.assertEqual(int(enlarged_red.sum()), 113)

    def test_automatic_display_size_fits_screen_without_upscaling(self):
        with mock.patch(
            "predict_video.available_display_bounds",
            return_value=(1280, 720),
        ):
            self.assertEqual(automatic_display_size(3840, 2160), (1280, 720))
            self.assertEqual(automatic_display_size(640, 480), (640, 480))

    def test_json_config_defaults_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "inference.json"
            config_path.write_text(
                json.dumps({
                    "mode": "video",
                    "input": "dataset/video/park_video.mp4",
                    "checkpoint": "original_repo/weights/SHTechA.pth",
                    "device": "auto",
                    "max_long_edge": 768,
                }),
                encoding="utf-8",
            )
            args = parse_args([
                "--config",
                str(config_path),
                "--device",
                "cpu",
            ])

        self.assertEqual(args.input, MODEL_ROOT / "dataset/video/park_video.mp4")
        self.assertEqual(
            args.checkpoint,
            MODEL_ROOT / "original_repo/weights/SHTechA.pth",
        )
        self.assertEqual(args.max_long_edge, 768)
        self.assertEqual(args.device, "cpu")

    def test_json_config_rejects_credentials_and_unknown_keys(self):
        cases = (
            {"source": "rtsp://user:password@camera.local/live"},
            {"unexpected_option": True},
        )
        for values in cases:
            with self.subTest(values=values):
                with tempfile.TemporaryDirectory() as temp_dir:
                    config_path = Path(temp_dir) / "inference.json"
                    config_path.write_text(json.dumps(values), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        parse_args(["--config", str(config_path)])

    def test_latest_frame_reader_bounds_queue_and_reconnects(self):
        frames = [
            np.full((8, 8, 3), value, dtype=np.uint8)
            for value in range(5)
        ]
        captures = []

        def capture_factory(source, backend, parameters):
            self.assertEqual(backend, cv2.CAP_FFMPEG)
            self.assertIn(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, parameters)
            capture = (
                FakeCapture(frames, delay=0.01)
                if not captures
                else FakeCapture(opened=False)
            )
            captures.append(capture)
            return capture

        reader = LatestFrameReader(
            "rtsp://camera.local/live",
            reconnect_interval=0.01,
            max_reconnect_attempts=1,
            open_timeout_ms=100,
            read_timeout_ms=100,
            capture_factory=capture_factory,
        )
        reader.start()
        observed_sequence = 0
        deadline = time.monotonic() + 2.0
        finished = False
        while time.monotonic() < deadline and not finished:
            (
                observed_sequence,
                _,
                _,
                _,
                finished,
                _,
            ) = reader.get_latest(observed_sequence, timeout=0.05)
        reader.stop()
        sequence, latest_frame, _, status, _, _ = reader.get_latest(0, timeout=0)

        self.assertTrue(finished)
        self.assertEqual(sequence, len(frames))
        self.assertEqual(int(latest_frame[0, 0, 0]), len(frames) - 1)
        self.assertEqual(reader.reconnection_attempts, 1)
        self.assertEqual(status, "DISCONNECTED")
        self.assertIn("FFmpeg could not open", reader.get_latest(0, timeout=0)[5])
        self.assertEqual(reader.source_frame_size, (8, 8))
        self.assertTrue(all(capture.released for capture in captures))

    def test_latest_frame_reader_retries_corrupt_frames_and_stops(self):
        captures = []
        corrupt_frame = np.zeros((8, 8), dtype=np.uint8)

        def capture_factory(source, backend, parameters):
            capture = FakeCapture([corrupt_frame])
            captures.append(capture)
            return capture

        reader = LatestFrameReader(
            "rtsp://camera.local/live",
            reconnect_interval=0,
            max_reconnect_attempts=1,
            open_timeout_ms=100,
            read_timeout_ms=100,
            capture_factory=capture_factory,
        )
        reader.start()
        sequence, frame, _, status, finished, reason = reader.get_latest(
            0, timeout=2
        )
        self.assertTrue(reader.stop())

        self.assertEqual(sequence, 0)
        self.assertIsNone(frame)
        self.assertEqual(status, "DISCONNECTED")
        self.assertTrue(finished)
        self.assertIn("corrupt", reason)
        self.assertEqual(reader.reconnection_attempts, 1)
        self.assertTrue(all(capture.released for capture in captures))

    def test_latest_frame_reader_surfaces_capture_exceptions_without_url(self):
        source = "rtsp://camera-user:secret@camera.local/live"
        captures = []

        class RaisingCapture(FakeCapture):
            def read(self):
                raise RuntimeError("decoder failed for " + source)

        def capture_factory(url, backend, parameters):
            capture = RaisingCapture()
            captures.append(capture)
            return capture

        reader = LatestFrameReader(
            source,
            reconnect_interval=0,
            max_reconnect_attempts=1,
            open_timeout_ms=100,
            read_timeout_ms=100,
            capture_factory=capture_factory,
        )
        reader.start()
        _, _, _, status, finished, reason = reader.get_latest(0, timeout=2)
        self.assertTrue(reader.stop())

        self.assertEqual(status, "DISCONNECTED")
        self.assertTrue(finished)
        self.assertIn("RuntimeError", reason)
        self.assertNotIn("secret", reason)
        self.assertNotIn(source, reason)
        self.assertTrue(all(capture.released for capture in captures))

    def test_partial_rtsp_results_are_saved_and_failure_is_raised(self):
        class FixedPointModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, samples):
                logits = torch.tensor(
                    [[[0.0, 5.0]]], device=samples.device, dtype=samples.dtype
                )
                points = torch.tensor(
                    [[[64.0, 64.0]]], device=samples.device, dtype=samples.dtype
                )
                return {"pred_logits": logits, "pred_points": points}

        args = type(
            "Args",
            (),
            {
                "record": False,
                "output": None,
                "overwrite": False,
                "reconnect_interval": 0,
                "max_reconnect_attempts": 1,
                "open_timeout_ms": 100,
                "read_timeout_ms": 100,
                "duration": 0,
                "max_frames": 0,
                "frame_skip": 1,
                "threshold": 0.5,
                "max_long_edge": 128,
                "low_max_count": 20,
                "moderate_max_count": 50,
                "no_display": True,
                "display_width": None,
                "display_height": None,
                "recording_fps": 15,
                "checkpoint": Path("original_repo/weights/SHTechA.pth"),
            },
        )()
        captures = []

        def capture_factory(source, backend, parameters):
            capture = FakeCapture(
                [np.zeros((128, 128, 3), dtype=np.uint8)]
                if not captures
                else (),
                opened=not captures,
            )
            captures.append(capture)
            return capture

        with mock.patch.dict(os.environ):
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            with tempfile.TemporaryDirectory() as temporary:
                with mock.patch("predict_video.MODEL_ROOT", Path(temporary)):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "partial CSV and summary",
                    ):
                        run_rtsp(
                            args,
                            FixedPointModel().eval(),
                            "rtsp://camera-user:secret@camera.local/live",
                            capture_factory=capture_factory,
                        )

                self.assertEqual(
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"],
                    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
                )
                summary_path = Path(temporary) / "outputs" / "rtsp" / (
                    "rtsp_video_summary.json"
                )
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                self.assertEqual(summary["total_processed_frames"], 1)
                self.assertEqual(summary["source_frame_size"], [128, 128])
                self.assertIn(
                    "FFmpeg could not open",
                    summary["stream_failure_reason"],
                )
                self.assertNotIn("secret", json.dumps(summary))
                self.assertTrue(
                    (
                        Path(temporary)
                        / "outputs"
                        / "rtsp"
                        / "rtsp_frame_counts.csv"
                    ).is_file()
                )
        self.assertTrue(all(capture.released for capture in captures))

    def test_pressing_q_stops_rtsp_and_releases_capture(self):
        class FixedPointModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, samples):
                logits = torch.tensor(
                    [[[0.0, 5.0]]], device=samples.device, dtype=samples.dtype
                )
                points = torch.tensor(
                    [[[64.0, 64.0]]], device=samples.device, dtype=samples.dtype
                )
                return {"pred_logits": logits, "pred_points": points}

        class ContinuousCapture(FakeCapture):
            def read(self):
                time.sleep(0.01)
                return True, np.zeros((128, 128, 3), dtype=np.uint8)

        args = type(
            "Args",
            (),
            {
                "record": False,
                "output": None,
                "overwrite": False,
                "reconnect_interval": 0,
                "max_reconnect_attempts": 1,
                "open_timeout_ms": 100,
                "read_timeout_ms": 100,
                "duration": 0,
                "max_frames": 0,
                "frame_skip": 1,
                "threshold": 0.5,
                "max_long_edge": 128,
                "low_max_count": 20,
                "moderate_max_count": 50,
                "no_display": False,
                "display_width": 128,
                "display_height": 128,
                "recording_fps": 15,
                "checkpoint": Path("original_repo/weights/SHTechA.pth"),
            },
        )()
        captures = []

        def capture_factory(source, backend, parameters):
            capture = ContinuousCapture()
            captures.append(capture)
            return capture

        with tempfile.TemporaryDirectory() as temporary:
            with (
                mock.patch("predict_video.MODEL_ROOT", Path(temporary)),
                mock.patch("predict_video.cv2.namedWindow"),
                mock.patch("predict_video.cv2.resizeWindow"),
                mock.patch("predict_video.cv2.imshow"),
                mock.patch("predict_video.cv2.waitKey", return_value=ord("q")),
                mock.patch("predict_video.cv2.destroyAllWindows") as destroy,
                mock.patch("predict_video.live_window_size", return_value=(128, 128)),
            ):
                run_rtsp(
                    args,
                    FixedPointModel().eval(),
                    "rtsp://camera.local/live",
                    capture_factory=capture_factory,
                )

            summary_path = (
                Path(temporary) / "outputs" / "rtsp" / "rtsp_video_summary.json"
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["interrupted_by_user"])
            self.assertIsNone(summary["stream_failure_reason"])
            destroy.assert_called()
        self.assertTrue(captures)
        self.assertTrue(all(capture.released for capture in captures))

    def test_rtsp_publishes_zone_medians_and_consistent_total(self):
        class FixedPointModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, samples):
                logits = torch.tensor(
                    [[[0.0, 5.0]]], device=samples.device, dtype=samples.dtype
                )
                points = torch.tensor(
                    [[[64.0, 64.0]]], device=samples.device, dtype=samples.dtype
                )
                return {"pred_logits": logits, "pred_points": points}

        args = type(
            "Args",
            (),
            {
                "record": False,
                "output": None,
                "overwrite": False,
                "reconnect_interval": 0,
                "max_reconnect_attempts": 1,
                "open_timeout_ms": 100,
                "read_timeout_ms": 100,
                "duration": 0,
                "max_frames": 1,
                "frame_skip": 1,
                "threshold": 0.5,
                "max_long_edge": 128,
                "low_max_count": 20,
                "moderate_max_count": 50,
                "no_display": True,
                "display_width": None,
                "display_height": None,
                "recording_fps": 15,
                "checkpoint": Path("original_repo/weights/SHTechA.pth"),
            },
        )()
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        config = create_config("entry-camera", frame)
        config["zones"] = [{
            "name": "Entry",
            "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "capacity": 10,
            "category": None,
            "thresholds": {"low_max": 0.5, "medium_max": 0.8},
        }]
        args.zone_config = config
        captures = []

        def capture_factory(source, backend, parameters):
            capture = (
                FakeCapture([frame], delay=0.01)
                if not captures
                else FakeCapture(opened=False)
            )
            captures.append(capture)
            return capture

        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch("predict_video.MODEL_ROOT", Path(temporary)), mock.patch(
                "predict_video.DEFAULT_WINDOW_SECONDS", 0.001
            ):
                run_rtsp(
                    args,
                    FixedPointModel().eval(),
                    "rtsp://camera.local/live",
                    capture_factory=capture_factory,
                )

            summary_path = Path(temporary) / "outputs" / "rtsp" / "rtsp_video_summary.json"
            csv_path = Path(temporary) / "outputs" / "rtsp" / "rtsp_frame_counts.csv"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["zone_occupancy"], {"Entry": 1})
            self.assertEqual(summary["total_occupancy"], 1)
            self.assertEqual(sum(summary["zone_occupancy"].values()), summary["total_occupancy"])
            self.assertEqual(summary["zone_occupancy_updates"][-1]["sample_count"], 1)
            with csv_path.open(encoding="utf-8", newline="") as result_file:
                row = next(csv.DictReader(result_file))
            self.assertEqual(json.loads(row["zone_occupancy_json"]), {"Entry": 1})
            self.assertIn("published_zone_occupancy_json", row)
        self.assertTrue(all(capture.released for capture in captures))

    def test_valid_point_filter_matches_drawable_points(self):
        outputs = {
            "pred_logits": torch.tensor([[[0.0, 5.0], [0.0, 5.0], [0.0, 5.0]]]),
            "pred_points": torch.tensor([[[4.0, 5.0], [20.0, 2.0], [float("nan"), 1.0]]]),
        }
        points = valid_prediction_points(
            outputs,
            threshold=0.5,
            original_size=(10, 10),
            resized_size=(10, 10),
        )
        self.assertEqual(points.shape, (1, 2))
        self.assertTrue(np.allclose(points[0], [4.0, 5.0]))


if __name__ == "__main__":
    unittest.main()
