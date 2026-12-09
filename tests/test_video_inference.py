import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import predict_video


class SingleFrameCapture:
    def __init__(self):
        self.frames = [np.zeros((128, 128, 3), dtype=np.uint8)]

    def isOpened(self):
        return True

    def get(self, property_id):
        return {
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_WIDTH: 128,
            cv2.CAP_PROP_FRAME_HEIGHT: 128,
            cv2.CAP_PROP_FRAME_COUNT: 1,
        }.get(property_id, 0)

    def read(self):
        if self.frames:
            return True, self.frames.pop()
        return False, None

    def release(self):
        pass


class RecordingWriter:
    def __init__(self, path):
        Path(path).touch()

    def isOpened(self):
        return True

    def write(self, _frame):
        pass

    def release(self):
        pass


class FixedPublicationAggregator:
    def __init__(self, last_published):
        self.last_published = last_published

    def submit(self, _zone_counts, _timestamp):
        pass

    def close(self):
        return None


@pytest.mark.parametrize(
    ("publication", "expected_flag", "expected_published_counts"),
    [
        (None, "False", ""),
        (
            {
                "zone_counts": {"North": 1},
                "total": 1,
                "sample_count": 1,
                "window_start": 0.0,
            },
            "True",
            '{"North":1}',
        ),
    ],
)
def test_video_zone_publication_flag_matches_frame_update(
    tmp_path,
    monkeypatch,
    publication,
    expected_flag,
    expected_published_counts,
):
    input_path = tmp_path / "input.mp4"
    input_path.touch()
    output_path = tmp_path / "annotated.mp4"
    checkpoint_path = PROJECT_ROOT / "original_repo" / "weights" / "SHTechA.pth"
    args = predict_video.parse_args(
        [
            "--mode",
            "video",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--checkpoint",
            str(checkpoint_path),
            "--device",
            "cpu",
            "--no-display",
            "--max-frames",
            "1",
        ]
    )
    args.zone_config = {
        "camera_id": "test-camera",
        "zones": [{"name": "North"}],
    }

    class FixedZoneAssigner:
        def __init__(self, _zone_config):
            pass

        def assign(self, *_args, **_kwargs):
            return {"North": 1}

    class FixedResourceMonitor:
        def sample(self):
            return {
                "cpu_percent": 0.0,
                "memory_mb": 10.0,
                "peak_memory_mb": 10.0,
            }

    monkeypatch.setattr(predict_video, "parse_args", lambda: args)
    monkeypatch.setattr(
        predict_video,
        "load_zone_config_for_source",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        predict_video,
        "resolve_device",
        lambda _device: torch.device("cpu"),
    )
    monkeypatch.setattr(predict_video, "load_model", lambda *_args: object())
    monkeypatch.setattr(
        predict_video,
        "prepare_and_infer",
        lambda *_args: (np.empty((0, 2)), 1.0, 1.0, 1.0),
    )
    monkeypatch.setattr(predict_video, "ZoneAssigner", FixedZoneAssigner)
    monkeypatch.setattr(
        predict_video,
        "AsyncWindowMedianAggregator",
        lambda *_args, **_kwargs: FixedPublicationAggregator(publication),
    )
    monkeypatch.setattr(
        predict_video,
        "ProcessResourceMonitor",
        FixedResourceMonitor,
    )
    monkeypatch.setattr(
        predict_video.cv2,
        "VideoCapture",
        lambda _path: SingleFrameCapture(),
    )
    monkeypatch.setattr(
        predict_video.cv2,
        "VideoWriter",
        lambda path, *_args: RecordingWriter(path),
    )
    monkeypatch.setattr(
        predict_video,
        "draw_overlay",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        predict_video,
        "draw_zone_overlay",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        predict_video,
        "warn_if_camera_frame_changed",
        lambda *_args: None,
    )
    monkeypatch.setattr(predict_video.torch, "set_num_threads", lambda _count: None)
    monkeypatch.setattr(
        predict_video.torch,
        "set_num_interop_threads",
        lambda _count: None,
    )
    monkeypatch.chdir(tmp_path)

    predict_video.main()

    with (tmp_path / "park_frame_counts.csv").open(
        newline="", encoding="utf-8"
    ) as csv_file:
        row = next(csv.DictReader(csv_file))

    assert row["occupancy_window_published"] == expected_flag
    assert row["zone_occupancy_json"] == '{"North":1}'
    assert row["published_zone_occupancy_json"] == expected_published_counts
