"""Lightweight post-processing for P2PNet point detections."""

import math
from collections import deque
import time

import numpy as np


def confidence_filter(points, scores, threshold=0.5):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if points.shape[0] != scores.shape[0]:
        raise ValueError("points and scores must contain the same number of detections")
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("confidence_threshold must be finite and between 0 and 1")
    keep = scores >= threshold
    return points[keep], scores[keep]


def validate_bounds(points, scores, frame_width, frame_height, edge_margin=0):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    margin = max(0, int(edge_margin))
    valid = (
        np.isfinite(points).all(axis=1)
        & (points[:, 0] >= margin)
        & (points[:, 0] < frame_width - margin)
        & (points[:, 1] >= margin)
        & (points[:, 1] < frame_height - margin)
    )
    return points[valid], scores[valid]


def duplicate_suppression(
    points,
    scores,
    distance=8.0,
    frame_height=None,
    perspective=False,
    near_distance=None,
    middle_distance=None,
    far_distance=None,
):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(points) == 0:
        return points.copy(), scores.copy()

    order = np.argsort(-scores, kind="stable")
    keep_indices = []
    for index in order:
        point = points[index]
        suppress = False
        for kept in keep_indices:
            kept_point = points[kept]
            if perspective and frame_height:
                y_fraction = float(point[1]) / float(frame_height)
                if y_fraction < 0.33:
                    local_distance = far_distance if far_distance is not None else distance
                elif y_fraction < 0.66:
                    local_distance = middle_distance if middle_distance is not None else distance
                else:
                    local_distance = near_distance if near_distance is not None else distance
            else:
                local_distance = distance
            if np.linalg.norm(point - kept_point) < float(local_distance):
                suppress = True
                break
        if not suppress:
            keep_indices.append(int(index))

    keep_indices = np.asarray(sorted(keep_indices), dtype=np.int64)
    return points[keep_indices], scores[keep_indices]


def roi_filter(points, scores, polygon):
    import cv2

    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    polygon_array = np.asarray(polygon, dtype=np.float32)
    keep = np.asarray([
        cv2.pointPolygonTest(polygon_array, (float(point[0]), float(point[1])), False) >= 0
        for point in points
    ], dtype=bool)
    return points[keep], scores[keep]


def scale_points(points, original_size, resized_size):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) == 0:
        return points.copy()
    original_width, original_height = original_size
    resized_width, resized_height = resized_size
    scaled = points.astype(np.float32, copy=True)
    scaled[:, 0] *= float(original_width) / float(resized_width)
    scaled[:, 1] *= float(original_height) / float(resized_height)
    return scaled


def should_process_frame(frame_index, frame_skip):
    frame_skip = int(frame_skip)
    if frame_skip < 1:
        raise ValueError("frame_skip must be at least 1")
    return frame_index % frame_skip == 0


class CentroidTracker:
    def __init__(
        self,
        max_matching_distance=25.0,
        max_missed_frames=5,
        confirmation=2,
        confirmation_window=3,
        coordinate_alpha=0.6,
    ):
        if max_matching_distance < 0:
            raise ValueError("max_matching_distance must be non-negative")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must be non-negative")
        if confirmation < 1 or confirmation_window < confirmation:
            raise ValueError("confirmation must be within 1..confirmation_window")
        if not 0 < coordinate_alpha <= 1:
            raise ValueError("coordinate_alpha must be in (0, 1]")
        self.max_matching_distance = float(max_matching_distance)
        self.max_missed_frames = int(max_missed_frames)
        self.confirmation = int(confirmation)
        self.confirmation_window = int(confirmation_window)
        self.coordinate_alpha = float(coordinate_alpha)
        self.tracks = {}
        self.next_track_id = 1
        self.frame_number = 0

    @property
    def active_tracks(self):
        confirmed = []
        for track_id, track in self.tracks.items():
            if track["confirmed"]:
                confirmed.append({
                    "id": track_id,
                    "raw": track["raw"].copy(),
                    "point": track["smoothed"].copy(),
                    "score": track["score"],
                    "predicted": track["predicted"],
                    "missed": track["missed"],
                })
        return sorted(confirmed, key=lambda item: item["id"])

    def predict(self, steps=1, count_missed=True):
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        self.frame_number += steps
        for track in self.tracks.values():
            track["smoothed"] += track["velocity"] * steps
            track["frames_since_detection"] += steps
            track["predicted"] = True
            if count_missed:
                track["missed"] += steps
                track["history"].extend(
                    [False] * min(steps, self.confirmation_window)
                )
        if count_missed:
            stale = [
                track_id
                for track_id, track in self.tracks.items()
                if track["missed"] > self.max_missed_frames
            ]
            for track_id in stale:
                del self.tracks[track_id]
        return self.active_tracks

    def update(self, points, scores=None):
        self.predict(count_missed=False)
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if scores is None:
            scores = np.ones(len(points), dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        candidates = []
        track_ids = sorted(self.tracks)
        for track_index, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            gate = self.max_matching_distance * max(
                track["frames_since_detection"],
                1,
            )
            for point_index, point in enumerate(points):
                distance = float(np.linalg.norm(point - track["smoothed"]))
                if distance <= gate:
                    candidates.append((distance, track_index, point_index))

        unmatched_points = set(range(len(points)))
        matched_track_ids = set()
        for _, track_index, point_index in sorted(candidates):
            track_id = track_ids[track_index]
            if track_id in matched_track_ids or point_index not in unmatched_points:
                continue
            track = self.tracks[track_id]
            raw = points[point_index]
            frames_since_detection = max(track["frames_since_detection"], 1)
            observed_velocity = (
                raw - track["raw"]
            ) / frames_since_detection
            track["velocity"] = (
                0.5 * track["velocity"] + 0.5 * observed_velocity
            )
            track["smoothed"] = (
                self.coordinate_alpha * raw
                + (1.0 - self.coordinate_alpha) * track["smoothed"]
            )
            track["raw"] = raw.copy()
            track["score"] = float(scores[point_index])
            track["missed"] = 0
            track["frames_since_detection"] = 0
            track["predicted"] = False
            track["history"].append(True)
            track["confirmed"] = (
                track["confirmed"]
                or sum(track["history"]) >= self.confirmation
            )
            matched_track_ids.add(track_id)
            unmatched_points.remove(point_index)

        for track_id, track in self.tracks.items():
            if track_id not in matched_track_ids:
                track["missed"] += 1
                track["history"].append(False)

        for index in sorted(unmatched_points):
            track_id = self.next_track_id
            self.next_track_id += 1
            raw = points[index].copy()
            self.tracks[track_id] = {
                "raw": raw,
                "smoothed": raw.copy(),
                "velocity": np.zeros(2, dtype=np.float32),
                "score": float(scores[index]),
                "missed": 0,
                "frames_since_detection": 0,
                "predicted": False,
                "history": deque([True], maxlen=self.confirmation_window),
                "confirmed": self.confirmation == 1,
            }

        stale = [
            track_id
            for track_id, track in self.tracks.items()
            if track["missed"] > self.max_missed_frames
        ]
        for track_id in stale:
            del self.tracks[track_id]

        return [
            track for track in self.active_tracks
            if not track["predicted"]
        ]


class CountEMA:
    def __init__(self, alpha=0.3):
        if not 0 < alpha <= 1:
            raise ValueError("count_ema_alpha must be in (0, 1]")
        self.alpha = float(alpha)
        self._value = None

    def update(self, raw_count):
        raw_count = int(raw_count)
        if self._value is None:
            self._value = float(raw_count)
        else:
            self._value = self.alpha * raw_count + (1.0 - self.alpha) * self._value
        return raw_count, self._value


class DetectionPostProcessor:
    def __init__(self, config=None):
        config = dict(config or {})
        self.config = config
        self.confidence_threshold = float(config.get("confidence_threshold", 0.5))
        self.duplicate_suppression_enabled = bool(config.get("duplicate_suppression", True))
        self.duplicate_distance = float(config.get("duplicate_distance", 8.0))
        self.edge_margin = int(config.get("edge_margin", 0))
        self.perspective = bool(config.get("perspective_suppression", False))
        self.near_distance = config.get(
            "perspective_near_distance",
            config.get("near_distance"),
        )
        self.middle_distance = config.get(
            "perspective_middle_distance",
            config.get("middle_distance"),
        )
        self.far_distance = config.get(
            "perspective_far_distance",
            config.get("far_distance"),
        )
        self.tracking_enabled = bool(config.get("temporal_tracking", True))
        coordinate_alpha = (
            float(config.get("coordinate_alpha", 0.6))
            if bool(config.get("coordinate_smoothing", True))
            else 1.0
        )
        self.tracker = CentroidTracker(
            max_matching_distance=float(config.get("track_max_distance", 25.0)),
            max_missed_frames=int(config.get("track_max_missed", 5)),
            confirmation=int(config.get("temporal_confirmation", 2)),
            confirmation_window=int(config.get("temporal_window", 3)),
            coordinate_alpha=coordinate_alpha,
        )
        self.tracked_points = np.empty((0, 2), dtype=np.float32)
        self.track_ids = ()
        self.last_tracking_ms = 0.0
        self.count_smoothing_enabled = bool(config.get("count_smoothing", True))
        self.count_smoother = CountEMA(float(config.get("count_ema_alpha", 0.3)))

    def advance(self, steps=1):
        if not self.tracking_enabled:
            self.tracked_points = np.empty((0, 2), dtype=np.float32)
            self.track_ids = ()
            self.last_tracking_ms = 0.0
            return self.tracked_points
        started = time.perf_counter()
        tracks = self.tracker.predict(steps)
        self.tracked_points = np.asarray(
            [track["point"] for track in tracks],
            dtype=np.float32,
        ).reshape(-1, 2)
        self.track_ids = tuple(track["id"] for track in tracks)
        self.last_tracking_ms = (time.perf_counter() - started) * 1000.0
        return self.tracked_points

    def clone(self):
        return type(self)(self.config)

    def process(self, points, scores, frame_width, frame_height):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        raw_count = len(points)
        points, scores = confidence_filter(points, scores, self.confidence_threshold)
        confidence_count = len(points)
        points, scores = validate_bounds(
            points, scores, frame_width, frame_height, self.edge_margin
        )
        if self.duplicate_suppression_enabled:
            points, scores = duplicate_suppression(
                points,
                scores,
                distance=self.duplicate_distance,
                frame_height=frame_height,
                perspective=self.perspective,
                near_distance=self.near_distance,
                middle_distance=self.middle_distance,
                far_distance=self.far_distance,
            )

        if self.tracking_enabled:
            tracking_started = time.perf_counter()
            fresh_tracks = self.tracker.update(points, scores)
            visible_tracks = self.tracker.active_tracks
            points = np.asarray(
                [track["point"] for track in fresh_tracks],
                dtype=np.float32,
            ).reshape(-1, 2)
            scores = np.asarray(
                [track["score"] for track in fresh_tracks],
                dtype=np.float32,
            )
            self.tracked_points = np.asarray(
                [track["point"] for track in visible_tracks],
                dtype=np.float32,
            ).reshape(-1, 2)
            self.track_ids = tuple(track["id"] for track in visible_tracks)
            if len(points) == 0:
                scores = np.empty((0,), dtype=np.float32)
            self.last_tracking_ms = (
                time.perf_counter() - tracking_started
            ) * 1000.0
        else:
            self.tracked_points = points.copy()
            self.track_ids = ()
            self.last_tracking_ms = 0.0

        if self.count_smoothing_enabled:
            raw_count_output, smoothed_count = self.count_smoother.update(len(points))
        else:
            raw_count_output, smoothed_count = len(points), float(len(points))
        return {
            "points": points,
            "scores": scores,
            "raw_count": raw_count_output,
            "smoothed_count": smoothed_count,
            "before_confidence_count": raw_count,
            "after_confidence_count": confidence_count,
        }
