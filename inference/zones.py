"""Validate camera polygon files and assign predictions to configured zones.

This module owns the existing per-camera annotation and occupancy semantics.
"""

import hashlib
import json
import math
import queue
import re
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np


CONFIG_VERSION = 1
DEFAULT_WINDOW_SECONDS = 4.0
DEFAULT_THRESHOLDS = {"low_max": 0.5, "medium_max": 0.8}


def _finite_point(point):
    return (
        isinstance(point, (list, tuple))
        and len(point) == 2
        and all(
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            for value in point
        )
    )


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a, b, c, d, include_touch=True):
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)
    if include_touch:
        return (
            ab_c * ab_d <= 0
            and cd_a * cd_b <= 0
            and max(min(a[0], b[0]), min(c[0], d[0]))
            <= min(max(a[0], b[0]), max(c[0], d[0]))
            and max(min(a[1], b[1]), min(c[1], d[1]))
            <= min(max(a[1], b[1]), max(c[1], d[1]))
        )
    return ab_c * ab_d < 0 and cd_a * cd_b < 0


def validate_polygon(polygon, label="Polygon", normalized=True):
    if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
        raise ValueError(f"{label} must contain at least three vertices.")
    if not all(_finite_point(point) for point in polygon):
        raise ValueError(f"{label} vertices must be finite x/y pairs.")
    points = [(float(point[0]), float(point[1])) for point in polygon]
    if normalized and any(not 0 <= value <= 1 for point in points for value in point):
        raise ValueError(f"{label} normalized coordinates must be between 0 and 1.")
    if any(
        points[index] == points[(index + 1) % len(points)]
        for index in range(len(points))
    ):
        raise ValueError(f"{label} must not contain duplicate consecutive vertices.")
    if len(set(points)) < 3:
        raise ValueError(f"{label} must contain at least three unique vertices.")
    area = abs(cv2.contourArea(np.asarray(points, dtype=np.float32)))
    if area <= 1e-8:
        raise ValueError(f"{label} must have non-zero area.")
    for first in range(len(points)):
        a, b = points[first], points[(first + 1) % len(points)]
        for second in range(first + 1, len(points)):
            if second in {first, (first + 1) % len(points)}:
                continue
            if first == 0 and second == len(points) - 1:
                continue
            c, d = points[second], points[(second + 1) % len(points)]
            if _segments_intersect(a, b, c, d):
                raise ValueError(f"{label} must not self-intersect.")
    return points


def polygons_overlap(first, second):
    first = validate_polygon(first, "First polygon")
    second = validate_polygon(second, "Second polygon")
    first_cv = np.asarray(first, dtype=np.float32)
    second_cv = np.asarray(second, dtype=np.float32)
    for polygon, other in ((first, second_cv), (second, first_cv)):
        samples = list(polygon)
        samples.extend(
            (
                (point[0] + polygon[(index + 1) % len(polygon)][0]) / 2,
                (point[1] + polygon[(index + 1) % len(polygon)][1]) / 2,
            )
            for index, point in enumerate(polygon)
        )
        samples.append(
            (
                sum(point[0] for point in polygon) / len(polygon),
                sum(point[1] for point in polygon) / len(polygon),
            )
        )
        if any(cv2.pointPolygonTest(other, tuple(point), False) > 0 for point in samples):
            return True
    for index_a, a in enumerate(first):
        b = first[(index_a + 1) % len(first)]
        for index_b, c in enumerate(second):
            d = second[(index_b + 1) % len(second)]
            if _segments_intersect(a, b, c, d, include_touch=False):
                return True
    return False


def points_in_polygon(points, polygon):
    polygon_array = np.asarray(
        validate_polygon(polygon, normalized=False),
        dtype=np.float32,
    )
    return [
        cv2.pointPolygonTest(polygon_array, (float(point[0]), float(point[1])), False) >= 0
        for point in points
    ]


def normalize_polygon(polygon, frame_width, frame_height):
    if (
        type(frame_width) is not int
        or type(frame_height) is not int
        or frame_width < 1
        or frame_height < 1
    ):
        raise ValueError("Frame dimensions must be positive.")
    if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
        raise ValueError("Polygon must contain at least three vertices.")
    if not all(_finite_point(point) for point in polygon):
        raise ValueError("Polygon vertices must be finite x/y pairs.")
    if any(
        x < 0 or x >= frame_width or y < 0 or y >= frame_height
        for x, y in polygon
    ):
        raise ValueError("Polygon points must be inside the reference image bounds.")
    points = validate_polygon(polygon, normalized=False)
    return [
        [float(x) / frame_width, float(y) / frame_height]
        for x, y in points
    ]


def denormalize_polygon(polygon, frame_width, frame_height):
    points = validate_polygon(polygon, normalized=True)
    return [
        [float(x) * frame_width, float(y) * frame_height]
        for x, y in points
    ]


def frame_signature(frame):
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("A valid reference frame is required.")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    thumbnail = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
    values = thumbnail.astype(np.float32)
    deviation = float(values.std())
    if deviation > 1e-5:
        values = (values - float(values.mean())) / deviation
        values = np.clip(values, -2.0, 2.0) / 2.0
    else:
        values.fill(0)
    return values.reshape(-1).round(3).tolist()


def check_frame_compatibility(config, frame, aspect_tolerance=0.03):
    reference = config["reference_frame"]
    height, width = frame.shape[:2]
    reference_width = reference["width"]
    reference_height = reference["height"]
    aspect_change = abs((width / height) / (reference_width / reference_height) - 1)
    warnings = []
    if aspect_change > aspect_tolerance:
        warnings.append(
            "Camera aspect ratio changed from "
            f"{reference_width}:{reference_height} to {width}:{height}; "
            "normalized zones may no longer align."
        )
    old_signature = reference.get("signature")
    if old_signature:
        new_signature = np.asarray(frame_signature(frame), dtype=np.float32)
        old_signature = np.asarray(old_signature, dtype=np.float32)
        if old_signature.shape != new_signature.shape:
            warnings.append("Reference-frame signature is invalid; camera framing is unverified.")
        elif float(np.mean(np.abs(old_signature - new_signature))) > 0.45:
            warnings.append(
                "Camera framing may have changed significantly; review zone alignment."
            )
    elif (width, height) != (reference_width, reference_height):
        warnings.append(
            "Frame resolution changed; normalized annotations are being reused "
            "based on aspect ratio only."
        )
    return warnings


def _unique_camera_filename(camera_id):
    if not isinstance(camera_id, str) or not camera_id.strip():
        raise ValueError("Camera identifier must be a non-empty string.")
    if camera_id != camera_id.strip():
        raise ValueError("Camera identifier must not have leading or trailing whitespace.")
    camera_id = camera_id.strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", camera_id).strip("-.")[:48] or "camera"
    suffix = hashlib.sha256(camera_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{suffix}.json"


def camera_config_path(config_dir, camera_id):
    return Path(config_dir) / _unique_camera_filename(camera_id)


def find_camera_config_path(config_dir, camera_id):
    expected_path = camera_config_path(config_dir, camera_id)
    if expected_path.is_file():
        return expected_path

    config_dir = Path(config_dir)
    if not config_dir.is_dir():
        return None
    matches = []
    for path in sorted(config_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as config_file:
                config = json.load(config_file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Could not read camera configuration file '{path}': {error}"
            ) from error
        if isinstance(config, dict) and config.get("camera_id") == camera_id:
            matches.append(path)
    if len(matches) > 1:
        raise ValueError(
            f"Multiple camera configuration files declare camera_id "
            f"'{camera_id}': " + ", ".join(str(path) for path in matches)
        )
    return matches[0] if matches else None


def load_camera_config(config_dir, camera_id):
    path = find_camera_config_path(config_dir, camera_id)
    if path is None:
        return None
    try:
        with path.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not load camera configuration file '{path}': {error}"
        ) from error
    validate_config(config, expected_camera_id=camera_id)
    return config


def save_camera_config(config_dir, config):
    validate_config(config)
    path = camera_config_path(config_dir, config["camera_id"])
    temporary_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as config_file:
            temporary_path = Path(config_file.name)
            json.dump(config, config_file, indent=2)
            config_file.write("\n")
        temporary_path.replace(path)
    except OSError as error:
        raise OSError(
            f"Could not save camera configuration to '{path}': {error}"
        ) from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return path


def _homography_from_calibration(calibration):
    if calibration is None:
        return None
    image_points = calibration.get("image_points", [])
    ground_points = calibration.get("ground_points", [])
    if (
        not isinstance(image_points, list)
        or not isinstance(ground_points, list)
        or len(image_points) < 4
        or len(image_points) != len(ground_points)
        or not all(_finite_point(point) for point in image_points + ground_points)
    ):
        raise ValueError("Ground calibration requires four or more paired finite points.")
    if any(not 0 <= coordinate <= 1 for point in image_points for coordinate in point):
        raise ValueError("Image calibration points must use normalized frame coordinates.")
    image = np.asarray(image_points, dtype=np.float64)
    ground = np.asarray(ground_points, dtype=np.float64)
    if np.linalg.matrix_rank(image[1:] - image[0]) < 2:
        raise ValueError("Image calibration points must not be collinear.")
    if np.linalg.matrix_rank(ground[1:] - ground[0]) < 2:
        raise ValueError("Ground calibration points must not be collinear.")
    matrix, inliers = cv2.findHomography(image, ground, method=0)
    if (
        matrix is None
        or not np.isfinite(matrix).all()
        or abs(float(np.linalg.det(matrix))) < 1e-12
        or np.linalg.matrix_rank(matrix) < 3
    ):
        raise ValueError("Ground calibration does not define a valid homography.")
    projected = cv2.perspectiveTransform(
        image.astype(np.float32).reshape(1, -1, 2), matrix
    )[0]
    errors = np.linalg.norm(projected - ground.astype(np.float32), axis=1)
    if not np.isfinite(errors).all() or float(np.sqrt(np.mean(errors ** 2))) > 0.05 * max(
        float(np.ptp(ground[:, 0])), float(np.ptp(ground[:, 1])), 1.0
    ):
        raise ValueError("Ground calibration reprojection error is too large.")
    return matrix


def validate_config(config, expected_camera_id=None):
    if not isinstance(config, dict):
        raise ValueError("Camera zone configuration must be a JSON object.")
    if type(config.get("version")) is not int or config.get("version") != CONFIG_VERSION:
        raise ValueError(f"Unsupported camera zone configuration version: {config.get('version')!r}.")
    camera_id = config.get("camera_id")
    if not isinstance(camera_id, str) or not camera_id.strip():
        raise ValueError("Configuration camera_id must be a non-empty string.")
    if camera_id != camera_id.strip():
        raise ValueError("Configuration camera_id must not have leading or trailing whitespace.")
    if expected_camera_id is not None and camera_id != expected_camera_id:
        raise ValueError("Camera configuration identifier does not match the selected camera.")
    reference = config.get("reference_frame")
    if (
        not isinstance(reference, dict)
        or type(reference.get("width")) is not int
        or type(reference.get("height")) is not int
        or reference["width"] < 1
        or reference["height"] < 1
    ):
        raise ValueError("Configuration must include positive reference-frame dimensions.")
    signature = reference.get("signature")
    if signature is not None and (
        not isinstance(signature, list)
        or len(signature) != 32 * 18
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in signature
        )
    ):
        raise ValueError("Reference-frame signature must contain 576 finite numeric values.")
    zones = config.get("zones")
    if not isinstance(zones, list):
        raise ValueError("Configuration zones must be a list.")
    names = set()
    zone_ids = set()
    for index, zone in enumerate(zones):
        label = f"Zone {index + 1}"
        if not isinstance(zone, dict):
            raise ValueError(f"{label} must be an object.")
        name = zone.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"{label} must have a unique, non-empty name.")
        names.add(name)
        if "zone_id" in zone:
            zone_id = zone["zone_id"]
            if (
                not isinstance(zone_id, str)
                or not zone_id.strip()
                or zone_id != zone_id.strip()
            ):
                raise ValueError(f"{label} zone_id must be a non-empty identifier.")
            if zone_id in zone_ids:
                raise ValueError(f"{label} zone_id '{zone_id}' is duplicated.")
            zone_ids.add(zone_id)
        validate_polygon(zone.get("polygon"), f"{label} polygon")
        capacity = zone.get("capacity")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"{label} capacity must be a positive integer.")
        if zone.get("category") is not None and not isinstance(zone["category"], str):
            raise ValueError(f"{label} category must be a string or null.")
        thresholds = zone.get("thresholds", DEFAULT_THRESHOLDS)
        if not isinstance(thresholds, dict):
            raise ValueError(f"{label} thresholds must be an object.")
        low_max = thresholds.get("low_max")
        medium_max = thresholds.get("medium_max")
        if (
            not isinstance(low_max, (int, float))
            or not isinstance(medium_max, (int, float))
            or isinstance(low_max, bool)
            or isinstance(medium_max, bool)
            or not math.isfinite(low_max)
            or not math.isfinite(medium_max)
            or not 0 <= low_max < medium_max <= 1
        ):
            raise ValueError(f"{label} thresholds must satisfy 0 <= low_max < medium_max <= 1.")
    exclusions = config.get("exclusion_regions", [])
    if not isinstance(exclusions, list):
        raise ValueError("Exclusion regions must be a list.")
    for index, exclusion in enumerate(exclusions):
        if not isinstance(exclusion, dict):
            raise ValueError(f"Exclusion region {index + 1} must be an object.")
        validate_polygon(exclusion.get("polygon"), f"Exclusion region {index + 1}")
    floor_boundary = config.get("floor_boundary")
    if floor_boundary is not None:
        validate_polygon(floor_boundary, "Floor boundary")
    _homography_from_calibration(config.get("ground_calibration"))
    return config


def create_config(camera_id, frame, zones=None, exclusion_regions=None):
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim not in {2, 3}
        or frame.shape[0] < 1
        or frame.shape[1] < 1
        or (frame.ndim == 3 and frame.shape[2] not in {1, 3})
    ):
        raise ValueError("A non-empty reference frame is required.")
    height, width = frame.shape[:2]
    config = {
        "version": CONFIG_VERSION,
        "camera_id": camera_id,
        "reference_frame": {
            "width": int(width),
            "height": int(height),
            "signature": frame_signature(frame),
        },
        "zones": list(zones or []),
        "exclusion_regions": list(exclusion_regions or []),
        "floor_boundary": None,
        "ground_calibration": None,
        "assignment": {
            "policy": "first_matching_zone_in_configuration_order",
            "point_reference": "p2pnet_head_point_approximation",
            "footpoint_estimator": None,
        },
    }
    return validate_config(config)


def zone_overlaps(config):
    overlaps = []
    zones = config.get("zones", [])
    for index, first in enumerate(zones):
        for second in zones[index + 1:]:
            if polygons_overlap(first["polygon"], second["polygon"]):
                overlaps.append((first["name"], second["name"]))
    return overlaps


def _project_points(points, homography):
    if not points:
        return []
    values = np.asarray(points, dtype=np.float64).reshape(1, -1, 2)
    projected = cv2.perspectiveTransform(values.astype(np.float32), homography)[0]
    if not np.isfinite(projected).all():
        raise ValueError("Ground-plane mapping produced non-finite positions.")
    return projected.tolist()


def assign_points_to_zones(points, config, frame_width, frame_height, footpoint_estimator=None, frame=None):
    return ZoneAssigner(config, footpoint_estimator=footpoint_estimator).assign(
        points,
        frame_width,
        frame_height,
        frame=frame,
    )


class ZoneAssigner:
    """Prevalidated polygon assignment with optional image-space footpoint estimation."""

    def __init__(self, config, footpoint_estimator=None):
        validate_config(config)
        self.config = config
        self.footpoint_estimator = footpoint_estimator
        self.exclusions = [
            np.asarray(entry["polygon"], dtype=np.float32)
            for entry in config.get("exclusion_regions", [])
        ]
        self.floor_boundary = (
            np.asarray(config["floor_boundary"], dtype=np.float32)
            if config.get("floor_boundary") is not None
            else None
        )
        homography = _homography_from_calibration(config.get("ground_calibration"))
        if homography is None:
            self.zone_polygons = [
                np.asarray(zone["polygon"], dtype=np.float32)
                for zone in config["zones"]
            ]
        else:
            self.zone_polygons = []
            for zone in config["zones"]:
                polygon = _project_points(zone["polygon"], homography)
                validate_polygon(polygon, "Calibrated zone polygon", normalized=False)
                self.zone_polygons.append(np.asarray(polygon, dtype=np.float32))
        self.homography = homography

    @staticmethod
    def _contains(polygon, point):
        return cv2.pointPolygonTest(
            polygon,
            (float(point[0]), float(point[1])),
            False,
        ) >= 0

    def assign(self, points, frame_width, frame_height, frame=None):
        """Assign image points once each; an estimator may return image-space ground contacts."""
        if frame_width < 1 or frame_height < 1:
            raise ValueError("Frame dimensions must be positive.")
        image_points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(image_points).all():
            raise ValueError("Prediction points must be finite.")
        image_points = np.unique(image_points, axis=0)
        if self.footpoint_estimator is not None:
            prediction_count = len(image_points)
            image_points = np.asarray(
                self.footpoint_estimator(image_points.copy(), frame), dtype=np.float64
            ).reshape(-1, 2)
            if image_points.shape[0] != prediction_count:
                raise ValueError(
                    "Footpoint estimator must return one position per unique prediction."
                )
            if not np.isfinite(image_points).all():
                raise ValueError("Footpoint estimator returned non-finite positions.")
        image_normalized = image_points / np.asarray([frame_width, frame_height])
        if self.homography is None:
            ground_points = image_normalized
        elif len(image_normalized):
            ground_points = cv2.perspectiveTransform(
                image_normalized.astype(np.float32).reshape(1, -1, 2),
                self.homography,
            )[0]
            if not np.isfinite(ground_points).all():
                raise ValueError("Ground-plane mapping produced non-finite positions.")
        else:
            ground_points = np.empty((0, 2), dtype=np.float32)

        counts = {zone["name"]: 0 for zone in self.config["zones"]}
        for position, ground_position in zip(image_normalized, ground_points):
            if any(self._contains(exclusion, position) for exclusion in self.exclusions):
                continue
            if self.floor_boundary is not None and not self._contains(
                self.floor_boundary, position
            ):
                continue
            if not np.isfinite(position).all():
                continue
            if self.homography is None and not np.all(
                (position >= 0) & (position <= 1)
            ):
                continue
            for zone, polygon in zip(self.config["zones"], self.zone_polygons):
                if self._contains(polygon, ground_position):
                    counts[zone["name"]] += 1
                    break
        return counts


class AsyncWindowMedianAggregator:
    """Non-blocking sample submission with median computation on a worker thread."""

    _STOP = object()

    def __init__(self, zone_names, window_seconds=DEFAULT_WINDOW_SECONDS, start_time=0.0):
        self._aggregator = WindowMedianAggregator(
            zone_names,
            window_seconds=window_seconds,
            start_time=start_time,
        )
        self._queue = queue.SimpleQueue()
        self._snapshot_lock = threading.Lock()
        self._published = None
        self._history = []
        self._error = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="p2pnet-occupancy-aggregator",
            daemon=True,
        )
        self._thread.start()

    @property
    def window_seconds(self):
        return self._aggregator.window_seconds

    @property
    def last_published(self):
        self._raise_worker_error()
        with self._snapshot_lock:
            return dict(self._published) if self._published is not None else None

    @property
    def published_updates(self):
        self._raise_worker_error()
        with self._snapshot_lock:
            return [dict(update) for update in self._history]

    def submit(self, counts, timestamp):
        if self._closed:
            raise RuntimeError("Occupancy aggregator is closed.")
        if self._error is not None:
            self._raise_worker_error()
        if not isinstance(counts, dict) or set(counts) != set(self._aggregator.zone_names):
            raise ValueError("Each sample must provide exactly one count for every configured zone.")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 0
            for value in counts.values()
        ):
            raise ValueError("Zone counts must be non-negative integers.")
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("Aggregation timestamps must be finite.")
        self._queue.put(
            (
                dict((name, int(counts[name])) for name in self._aggregator.zone_names),
                timestamp,
            )
        )

    def _publish(self, publication):
        if publication is not None:
            with self._snapshot_lock:
                self._published = dict(publication)
                self._history.append(dict(publication))

    def _run(self):
        try:
            while True:
                item = self._queue.get()
                if item is self._STOP:
                    self._publish(self._aggregator.flush())
                    return
                counts, timestamp = item
                self._publish(self._aggregator.add(counts, timestamp))
        except Exception as error:
            self._error = error

    def _raise_worker_error(self):
        if self._error is not None:
            raise RuntimeError("Occupancy aggregation worker failed.") from self._error

    def close(self):
        if not self._closed:
            self._closed = True
            self._queue.put(self._STOP)
            self._thread.join()
        self._raise_worker_error()
        return self.last_published


def occupancy_details(counts, config):
    details = {}
    for zone in config["zones"]:
        count = int(counts.get(zone["name"], 0))
        capacity = zone["capacity"]
        percentage = count * 100.0 / capacity
        thresholds = zone.get("thresholds", DEFAULT_THRESHOLDS)
        low, medium = thresholds["low_max"] * 100.0, thresholds["medium_max"] * 100.0
        status = "Low" if percentage <= low else "Medium" if percentage <= medium else "High"
        details[zone["name"]] = {
            "count": count,
            "capacity": capacity,
            "percentage": percentage,
            "status": status,
        }
    return details


class WindowMedianAggregator:
    def __init__(self, zone_names, window_seconds=DEFAULT_WINDOW_SECONDS, start_time=0.0):
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("Aggregation window must be a positive finite duration.")
        self.zone_names = tuple(zone_names)
        if len(set(self.zone_names)) != len(self.zone_names):
            raise ValueError("Zone names must be unique.")
        self.window_seconds = float(window_seconds)
        self.window_start = float(start_time)
        self.samples = []
        self.last_published = None

    def _publish(self):
        if not self.samples:
            return None
        medians = {}
        for name in self.zone_names:
            median = float(np.median([sample[name] for sample in self.samples]))
            medians[name] = int(math.floor(median + 0.5))
        result = {
            "zone_counts": medians,
            "total": sum(medians.values()),
            "sample_count": len(self.samples),
            "window_start": self.window_start,
        }
        self.last_published = result
        self.samples.clear()
        return result

    def _advance(self, now):
        now = float(now)
        if not math.isfinite(now) or now < self.window_start:
            raise ValueError("Aggregation timestamps must be finite and non-decreasing.")
        elapsed = now - self.window_start
        if elapsed < self.window_seconds:
            return None
        result = self._publish()
        elapsed_windows = max(1, int(elapsed // self.window_seconds))
        self.window_start += elapsed_windows * self.window_seconds
        return result

    def add(self, counts, now):
        if not isinstance(counts, dict) or set(counts) != set(self.zone_names):
            raise ValueError("Each sample must provide exactly one count for every configured zone.")
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0 for value in counts.values()):
            raise ValueError("Zone counts must be non-negative integers.")
        published = self._advance(now)
        self.samples.append({name: int(counts[name]) for name in self.zone_names})
        return published

    def advance(self, now):
        return self._advance(now)

    def flush(self):
        return self._publish()

    def seconds_until_update(self, now):
        now = float(now)
        if not math.isfinite(now):
            raise ValueError("Aggregation timestamps must be finite.")
        elapsed = max(0.0, now - self.window_start)
        remainder = elapsed % self.window_seconds
        return self.window_seconds - remainder if remainder else self.window_seconds
