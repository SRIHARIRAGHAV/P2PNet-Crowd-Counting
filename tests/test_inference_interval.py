import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import predict_video
import test_inference


class FrameSource:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = False

    def read(self):
        try:
            return True, next(self.frames)
        except StopIteration:
            return False, None

    def release(self):
        self.released = True


class RecordedCapture(FrameSource):
    def isOpened(self):
        return True

    def get(self, property_id):
        if property_id == predict_video.cv2.CAP_PROP_FPS:
            return 30.0
        return 0


def test_recorded_video_displays_the_latest_count_between_updates():
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(5)]
    capture = RecordedCapture(frames)
    timestamps = iter([0.0, 4.99, 5.0, 9.99, 10.0])
    current_time = [next(timestamps)]
    rendered = []
    inference_times = []
    displayed_frames = [0]
    points = [
        np.zeros((8, 2), dtype=np.float32),
        np.zeros((7, 2), dtype=np.float32),
        np.zeros((9, 2), dtype=np.float32),
    ]

    def infer(*_args):
        inference_times.append(current_time[0])
        return points[len(inference_times) - 1], 1.0, 1.0, 1.0

    def show_frame(_frame, window_created):
        displayed_frames[0] += 1
        if displayed_frames[0] < len(frames):
            current_time[0] = next(timestamps)
        return window_created, False

    def draw(_frame, active_points, *_args, **kwargs):
        rendered.append(
            (kwargs["display_count"], len(kwargs["marker_points"]))
        )

    args = SimpleNamespace(
        threshold=0.5,
        max_long_edge=128,
        low_max_count=20,
        moderate_max_count=50,
        marker_radius=2,
    )
    with mock.patch.object(
        predict_video.time,
        "monotonic",
        side_effect=lambda: current_time[0],
    ), mock.patch.object(
        test_inference.cv2,
        "VideoCapture",
        return_value=capture,
    ), mock.patch.object(
        predict_video,
        "prepare_and_infer",
        side_effect=infer,
    ), mock.patch.object(
        predict_video,
        "draw_overlay",
        side_effect=draw,
    ), mock.patch.object(
        test_inference,
        "_show_frame",
        side_effect=show_frame,
    ), mock.patch.object(predict_video.cv2, "destroyAllWindows"):
        test_inference._run_recorded_video(Path("sample.mp4"), object(), args)

    assert inference_times == [0.0, 5.0, 10.0]
    assert [count for count, _ in rendered] == [8, 8, 7, 7, 9]
    assert [marker_count for _, marker_count in rendered] == [8, 0, 7, 0, 9]
    assert capture.released


def test_live_inference_is_throttled_and_count_is_retained_on_failure():
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(7)]
    source = FrameSource(frames)
    timestamps = iter([0.0, 1.0, 4.99, 5.0, 6.0, 9.99, 10.0])
    current_time = [next(timestamps)]
    rendered = []
    inference_times = []
    displayed_frames = [0]
    points = [
        np.asarray([[1.0, 1.0], [2.0, 2.0]]),
        RuntimeError("temporary inference failure"),
        np.asarray([[3.0, 3.0]]),
    ]

    def infer(*_args):
        inference_times.append(current_time[0])
        result = points[len(inference_times) - 1]
        if isinstance(result, Exception):
            raise result
        return result, 2.0, 1.0, 1.0

    def show_frame(_frame, window_created):
        displayed_frames[0] += 1
        if displayed_frames[0] < len(frames):
            current_time[0] = next(timestamps)
        return window_created, displayed_frames[0] == len(frames)

    def draw_live(_frame, _points, *_args, **kwargs):
        rendered.append(
            (kwargs["display_count"], len(kwargs["marker_points"]))
        )

    args = SimpleNamespace(
        threshold=0.5,
        max_long_edge=128,
        low_max_count=20,
        moderate_max_count=50,
        marker_radius=2,
    )
    with mock.patch.object(
        predict_video.time,
        "monotonic",
        side_effect=lambda: current_time[0],
    ), mock.patch.object(
        predict_video,
        "prepare_and_infer",
        side_effect=infer,
    ), mock.patch.object(
        predict_video,
        "draw_live_overlay",
        side_effect=draw_live,
    ), mock.patch.object(
        test_inference,
        "_show_frame",
        side_effect=show_frame,
    ), mock.patch.object(predict_video.cv2, "destroyAllWindows"):
        test_inference._run_live_frames(source, object(), args, "USB camera")

    assert inference_times == [0.0, 5.0, 10.0]
    assert all(
        later - earlier >= predict_video.COUNT_UPDATE_INTERVAL
        for earlier, later in zip(inference_times, inference_times[1:])
    )
    assert [count for count, _ in rendered] == [2, 2, 2, 2, 2, 2, 1]
    assert [marker_count for _, marker_count in rendered] == [2, 0, 0, 0, 0, 0, 1]
    assert source.released
