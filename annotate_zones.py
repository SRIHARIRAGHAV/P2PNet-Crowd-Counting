"""Interactive editor for camera-specific polygon annotations used by inference.

It saves and validates the project's existing per-camera zone JSON format.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from inference.zones import (
    DEFAULT_THRESHOLDS,
    check_frame_compatibility,
    camera_config_path,
    create_config,
    load_camera_config,
    normalize_polygon,
    points_in_polygon,
    save_camera_config,
    validate_config,
    zone_overlaps,
)
MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = MODEL_ROOT / "configs" / "cameras"
WINDOW_NAME = "P2PNet Camera Zone Annotation"
COLORS = ((40, 220, 40), (255, 170, 30), (220, 80, 240), (30, 210, 230), (255, 90, 90))
DEFAULT_ZONE_CAPACITY = 20
CLOSE_POINT_RADIUS = 8


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Draw and save custom zones for an existing P2PNet camera."
    )
    parser.add_argument("--camera-id", required=True, help="Stable camera identifier used by prediction.")
    parser.add_argument("--source", required=True, type=Path, help="Local snapshot or video file; RTSP is not opened.")
    parser.add_argument("--frame-index", type=int, default=0, help="Video frame to use as the annotation reference.")
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    return parser.parse_args(argv)


def load_reference_frame(source, frame_index):
    if frame_index < 0:
        raise ValueError("--frame-index cannot be negative.")
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Reference image or video does not exist: {source}")
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is not None:
        if frame_index:
            raise ValueError("--frame-index applies only to a video; image snapshots use frame 0.")
        return image
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not read the local reference file '{source}'.")
        if frame_index:
            sought = capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            if not sought:
                frame = None
                ok = False
                for _ in range(frame_index + 1):
                    ok, frame = capture.read()
                    if not ok:
                        break
            else:
                ok, frame = capture.read()
        else:
            ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError(f"Could not decode reference frame {frame_index} from '{source}'.")
        return frame
    finally:
        capture.release()


class ZoneAnnotationUI:
    def __init__(self, frame, config, input_func=None, output_fn=print):
        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[0] < 1
            or frame.shape[1] < 1
            or frame.shape[2] != 3
        ):
            raise ValueError("A non-empty reference frame is required.")
        self.frame = frame.copy()
        self.height, self.width = frame.shape[:2]
        self.config = copy.deepcopy(config)
        validate_config(self.config)
        reference = self.config["reference_frame"]
        aspect_change = abs(
            (self.width / self.height)
            / (reference["width"] / reference["height"])
            - 1
        )
        self.aspect_compatible = aspect_change <= 0.03
        if (self.width, self.height) != (
            reference["width"],
            reference["height"],
        ):
            output_fn(
                "WARNING: annotation image dimensions differ from the saved "
                "reference frame; existing reference dimensions will be preserved."
            )
        if not self.aspect_compatible:
            output_fn(
                "Polygon editing is disabled because the annotation image aspect "
                "ratio differs from the saved reference frame."
            )
        self.input_func = input if input_func is None else input_func
        self.output_fn = output_fn
        self.scale = min(1.0, 1280 / self.width, 720 / self.height)
        self.display_size = (
            max(1, round(self.width * self.scale)),
            max(1, round(self.height * self.scale)),
        )
        self.drawing_kind = None
        self.drawing = []
        self.replacing_zone_index = None
        self.calibration_mode = False
        self.calibration_points = []
        self.selected = None
        self.drag = None
        self.moving = False
        self.saved = False

    def _to_image(self, x, y):
        return int(x / self.scale), int(y / self.scale)

    def _to_normalized(self, x, y):
        return [x / self.width, y / self.height]

    def _read_input(self, prompt):
        try:
            return self.input_func(prompt).strip()
        except EOFError:
            self.output_fn("Input ended; the current action was cancelled.")
            return None

    def start_drawing(self, kind="zone"):
        if kind not in {"zone", "exclusion", "floor"}:
            raise ValueError(f"Unsupported polygon kind: {kind}")
        self.drawing_kind = kind
        self.drawing = []
        self.replacing_zone_index = None

    def redraw_selected_zone(self):
        if self.selected is None or self.selected[0] != "zone":
            self.output_fn("Select a zone before redrawing it.")
            return False
        self.drawing_kind = "zone"
        self.drawing = []
        self.replacing_zone_index = self.selected[1]
        self.output_fn("Click replacement vertices; click the first marker or press Enter to finish.")
        return True

    def add_point(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            self.output_fn("Point is outside the reference image; click inside it.")
            return False
        point = (int(x), int(y))
        if self.drawing and point == self.drawing[-1]:
            self.output_fn("Point duplicates the previous vertex.")
            return False
        if (
            self.drawing_kind is not None
            and len(self.drawing) >= 3
            and np.hypot(
                point[0] - self.drawing[0][0],
                point[1] - self.drawing[0][1],
            ) <= CLOSE_POINT_RADIUS / self.scale
        ):
            self._finish_polygon()
            return True
        self.drawing.append(point)
        return True

    def undo_point(self):
        if self.drawing:
            self.drawing.pop()
        elif self.calibration_points:
            self.calibration_points.pop()

    def clear_drawing(self):
        if self.drawing_kind is not None:
            self.drawing = []

    def _regions(self):
        regions = [("zone", index, zone["polygon"]) for index, zone in enumerate(self.config["zones"])]
        regions += [
            ("exclusion", index, item["polygon"])
            for index, item in enumerate(self.config["exclusion_regions"])
        ]
        if self.config.get("floor_boundary") is not None:
            regions.append(("floor", 0, self.config["floor_boundary"]))
        return regions

    def _select_at(self, x, y):
        point = self._to_normalized(x, y)
        for kind, index, polygon in reversed(self._regions()):
            if points_in_polygon([point], polygon)[0]:
                self.selected = (kind, index)
                return
        self.selected = None

    def _mouse(self, event, x, y, flags, _parameter):
        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
            return
        if not (0 <= x < self.display_size[0] and 0 <= y < self.display_size[1]):
            if event == cv2.EVENT_LBUTTONDOWN and self.drawing_kind:
                self.output_fn("Point is outside the reference image; click inside it.")
            return
        image_x, image_y = self._to_image(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.calibration_mode:
                self.calibration_points.append(self._to_normalized(image_x, image_y))
                return
            if self.drawing_kind:
                self.add_point(image_x, image_y)
                return
            self._select_at(image_x, image_y)
            if self.selected is None:
                return
            kind, index = self.selected
            points = None
            for region_kind, region_index, polygon in self._regions():
                if (region_kind, region_index) == self.selected:
                    points = polygon
                    break
            if points is None:
                self.selected = None
                return
            pixel_points = [(px * self.width, py * self.height) for px, py in points]
            nearest = min(
                range(len(pixel_points)),
                key=lambda point_index: (pixel_points[point_index][0] - image_x) ** 2
                + (pixel_points[point_index][1] - image_y) ** 2,
            )
            distance = np.hypot(
                pixel_points[nearest][0] - image_x,
                pixel_points[nearest][1] - image_y,
            )
            self.drag = {
                "kind": kind,
                "index": index,
                "points": copy.deepcopy(points),
                "vertex": nearest if distance <= 16 / self.scale else None,
                "start": (image_x, image_y),
            }
        elif event == cv2.EVENT_MOUSEMOVE and self.drag and flags & cv2.EVENT_FLAG_LBUTTON:
            if not self.aspect_compatible:
                return
            kind, index = self.drag["kind"], self.drag["index"]
            points = self._polygon_for(kind, index)
            original = self.drag["points"]
            if self.drag["vertex"] is not None:
                points[self.drag["vertex"]] = self._to_normalized(image_x, image_y)
            elif self.moving:
                dx = (image_x - self.drag["start"][0]) / self.width
                dy = (image_y - self.drag["start"][1]) / self.height
                points[:] = [
                    [min(1.0, max(0.0, x + dx)), min(1.0, max(0.0, y + dy))]
                    for x, y in original
                ]

    def _polygon_for(self, kind, index):
        if kind == "zone":
            return self.config["zones"][index]["polygon"]
        if kind == "exclusion":
            return self.config["exclusion_regions"][index]["polygon"]
        return self.config["floor_boundary"]

    def _draw(self):
        display = cv2.resize(self.frame, self.display_size, interpolation=cv2.INTER_AREA)
        for index, zone in enumerate(self.config["zones"]):
            self._draw_polygon(
                display,
                zone["polygon"],
                COLORS[index % len(COLORS)],
                f'{zone["name"]} [{zone["capacity"]}]',
                self.selected == ("zone", index),
            )
        for index, region in enumerate(self.config["exclusion_regions"]):
            self._draw_polygon(
                display,
                region["polygon"],
                (0, 0, 255),
                region.get("name", f"Exclusion {index + 1}"),
                self.selected == ("exclusion", index),
            )
        if self.config.get("floor_boundary") is not None:
            self._draw_polygon(display, self.config["floor_boundary"], (255, 255, 0), "Floor boundary")
        if self.drawing:
            for point in self.drawing:
                cv2.circle(display, (round(point[0] * self.scale), round(point[1] * self.scale)), 4, (255, 255, 255), -1)
            if len(self.drawing) > 1:
                cv2.polylines(
                    display,
                    [np.asarray([[round(px * self.scale), round(py * self.scale)] for px, py in self.drawing], np.int32)],
                    False,
                    (255, 255, 255),
                    2,
                )
            cv2.putText(
                display,
                "Click the starting marker to close | Enter to finish | "
                "u undo | c clear | r redraw",
                (12, max(72, display.shape[0] - 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        for point in self.calibration_points:
            cv2.circle(
                display,
                (round(point[0] * self.width * self.scale), round(point[1] * self.height * self.scale)),
                5,
                (0, 255, 255),
                -1,
            )
        help_lines = (
            "z zone | x exclusion | f floor | g ground refs | click start or Enter closes polygon | "
            "click select / drag vertex | m move",
            "n rename | c capacity / clear while drawing | k category | t thresholds | "
            "d delete | u undo | r redraw | p preview | s save | q quit",
        )
        for index, line in enumerate(help_lines):
            cv2.putText(display, line, (12, 24 + index * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        return display

    def _draw_polygon(self, display, polygon, color, label, selected=False):
        points = np.asarray(
            [
                (round(x * self.width * self.scale), round(y * self.height * self.scale))
                for x, y in polygon
            ],
            dtype=np.int32,
        )
        overlay = display.copy()
        cv2.fillPoly(overlay, [points], color)
        cv2.addWeighted(overlay, 0.22, display, 0.78, 0, display)
        cv2.polylines(display, [points], True, color, 3 if selected else 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(display, tuple(point), 4, color, -1, cv2.LINE_AA)
        x, y = points[0]
        cv2.putText(display, label, (int(x), max(18, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    def _finish_polygon(self):
        if not self.drawing_kind:
            return
        if not self.aspect_compatible:
            self.output_fn(
                "Polygon was not saved: use an image with the saved reference "
                "frame aspect ratio."
            )
            return
        if len(self.drawing) < 3:
            self.output_fn("A polygon needs at least three vertices.")
            return
        try:
            polygon = normalize_polygon(self.drawing, self.width, self.height)
        except ValueError as error:
            self.output_fn(f"Invalid polygon: {error}")
            return
        if self.drawing_kind == "zone":
            replacing_index = self.replacing_zone_index
            original_zone = None
            if replacing_index is None:
                name, zone_id = self._next_zone_identity()
                zone = {
                    "zone_id": zone_id,
                    "name": name,
                    "polygon": polygon,
                    "capacity": DEFAULT_ZONE_CAPACITY,
                    "category": None,
                    "thresholds": copy.deepcopy(DEFAULT_THRESHOLDS),
                }
                self.config["zones"].append(zone)
                zone_index = len(self.config["zones"]) - 1
            else:
                original_zone = copy.deepcopy(
                    self.config["zones"][replacing_index]
                )
                zone = {
                    **original_zone,
                    "polygon": polygon,
                }
                self.config["zones"][replacing_index] = zone
                zone_index = replacing_index
            try:
                validate_config(self.config)
            except ValueError as error:
                if replacing_index is None:
                    self.config["zones"].pop()
                else:
                    self.config["zones"][replacing_index] = original_zone
                self.output_fn(f"Zone was not saved: {error}")
                return
            self.selected = ("zone", zone_index)
            self.replacing_zone_index = None
            if replacing_index is None:
                self.output_fn(
                    f"Created {zone['name']}; press n to rename it, c to change "
                    "capacity, and s to confirm and save."
                )
            else:
                self.output_fn(f"Redrew {zone['name']}; press s to confirm and save.")
        elif self.drawing_kind == "exclusion":
            name = f"Exclusion {len(self.config['exclusion_regions']) + 1}"
            self.config["exclusion_regions"].append({"name": name, "polygon": polygon})
            self.selected = ("exclusion", len(self.config["exclusion_regions"]) - 1)
        else:
            self.config["floor_boundary"] = polygon
            self.selected = ("floor", 0)
        self.drawing = []
        self.drawing_kind = None

    def _next_zone_identity(self):
        names = {zone["name"] for zone in self.config["zones"]}
        zone_ids = {
            zone["zone_id"]
            for zone in self.config["zones"]
            if isinstance(zone.get("zone_id"), str)
        }
        index = 1
        while True:
            name = f"Zone {index}"
            zone_id = f"zone-{index}"
            if name not in names and zone_id not in zone_ids:
                return name, zone_id
            index += 1

    def _finish_calibration(self):
        if len(self.calibration_points) < 4:
            self.output_fn("Ground-plane calibration needs at least four image reference points.")
            return
        ground_points = []
        for index in range(len(self.calibration_points)):
            while True:
                value = self._read_input(
                    f"Ground-plane x,y for reference point {index + 1}: "
                )
                if value is None:
                    self.calibration_mode = False
                    return
                try:
                    x_value, y_value = (float(part.strip()) for part in value.split(","))
                    if not np.isfinite([x_value, y_value]).all():
                        raise ValueError
                    ground_points.append([x_value, y_value])
                    break
                except ValueError:
                    self.output_fn("Enter two finite numeric coordinates separated by a comma.")
        previous_calibration = copy.deepcopy(self.config.get("ground_calibration"))
        self.config["ground_calibration"] = {
            "image_points": self.calibration_points,
            "ground_points": ground_points,
        }
        try:
            validate_config(self.config)
        except ValueError as error:
            self.config["ground_calibration"] = previous_calibration
            self.output_fn(f"Calibration rejected: {error}")
        self.calibration_points = []
        self.calibration_mode = False

    def _selected_zone(self):
        if self.selected and self.selected[0] == "zone":
            return self.config["zones"][self.selected[1]]
        self.output_fn("Select a zone by clicking inside its polygon first.")
        return None

    def _preview(self):
        try:
            validate_config(self.config)
        except ValueError as error:
            self.output_fn(f"Configuration is invalid: {error}")
            return
        overlaps = zone_overlaps(self.config)
        self.output_fn(json.dumps(self.config, indent=2))
        if overlaps:
            self.output_fn("WARNING: overlapping zones detected: " + ", ".join(f"{a} / {b}" for a, b in overlaps))
            self.output_fn("Assignment policy: each prediction goes to the first matching zone in saved configuration order.")
        else:
            self.output_fn("No overlapping zones detected.")
        if self.config.get("ground_calibration"):
            self.output_fn("Ground-plane homography is configured; P2PNet head points remain an approximate ground-position proxy.")
        else:
            self.output_fn("No ground calibration: assignment uses image-coordinate polygons.")

    def _save(self, config_dir):
        if not self.config["zones"]:
            self.output_fn("Add at least one zone before saving this configuration.")
            return
        try:
            validate_config(self.config)
        except ValueError as error:
            self.output_fn(f"Configuration was not saved: {error}")
            return
        overlaps = zone_overlaps(self.config)
        if overlaps:
            self.output_fn("WARNING: overlapping zones: " + ", ".join(f"{a} / {b}" for a, b in overlaps))
            self.output_fn("The first matching zone in configuration order receives each prediction.")
        if self.config.get("ground_calibration") is None:
            self.output_fn("WARNING: no ground calibration; image-coordinate counting is approximate.")
        answer = self._read_input("Save this complete configuration? [y/N]: ")
        if answer is None:
            return
        answer = answer.lower()
        if answer != "y":
            return
        try:
            validate_config(self.config)
            path = save_camera_config(config_dir, self.config)
        except (OSError, ValueError) as error:
            self.output_fn(f"Configuration was not saved: {error}")
            return
        self.saved = True
        self.output_fn(f"Saved camera configuration: {path}")

    def run(self, config_dir):
        window_created = False
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
            window_created = True
            cv2.setMouseCallback(WINDOW_NAME, self._mouse)
            while True:
                cv2.imshow(WINDOW_NAME, self._draw())
                key = cv2.waitKey(25) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == ord("z"):
                    self.start_drawing("zone")
                    self.output_fn("Click zone vertices; click the first marker or press Enter to finish.")
                elif key == ord("x"):
                    self.start_drawing("exclusion")
                    self.output_fn("Click exclusion-region vertices; click the first marker or press Enter to finish.")
                elif key == ord("f"):
                    self.start_drawing("floor")
                    self.output_fn("Click floor-boundary vertices; click the first marker or press Enter to finish.")
                elif key == ord("g"):
                    if self.calibration_mode:
                        if len(self.calibration_points) < 4:
                            self.output_fn("Mark at least four reference points before finishing calibration.")
                        else:
                            self.calibration_mode = False
                            self._finish_calibration()
                    else:
                        self.calibration_points = []
                        self.calibration_mode = True
                        self.output_fn("Click at least four known ground reference locations, then press Enter.")
                elif key in (10, 13):
                    if self.calibration_mode:
                        if len(self.calibration_points) >= 4:
                            self.calibration_mode = False
                            self._finish_calibration()
                        else:
                            self.output_fn("Mark at least four reference points before finishing calibration.")
                    else:
                        self._finish_polygon()
                elif key == ord("u"):
                    self.undo_point()
                elif key == ord("r"):
                    if self.drawing_kind:
                        self.clear_drawing()
                        self.output_fn("Current polygon cleared; click new vertices to redraw it.")
                    elif self.selected and self.selected[0] == "zone":
                        self.redraw_selected_zone()
                    else:
                        self.output_fn("Press z to start a new zone polygon before redrawing.")
                elif key == ord("c"):
                    if self.drawing_kind:
                        self.clear_drawing()
                        self.output_fn("All current polygon points cleared.")
                    else:
                        zone = self._selected_zone()
                        if zone:
                            try:
                                value = self._read_input(
                                    "New capacity (positive integer): "
                                )
                                if value is None:
                                    continue
                                capacity = int(value)
                                if capacity < 1:
                                    raise ValueError
                                zone["capacity"] = capacity
                            except ValueError:
                                self.output_fn("Capacity must be a positive integer.")
                elif key == ord("m"):
                    self.moving = not self.moving
                    self.output_fn(f"Polygon move mode {'enabled' if self.moving else 'disabled'}; otherwise drag a vertex.")
                elif key == ord("n"):
                    zone = self._selected_zone()
                    if zone:
                        name = self._read_input("New zone name: ")
                        if name is None:
                            continue
                        if name and all(item is zone or item["name"] != name for item in self.config["zones"]):
                            zone["name"] = name
                        elif name:
                            self.output_fn("Zone name must be unique and non-empty.")
                elif key == ord("k"):
                    zone = self._selected_zone()
                    if zone:
                        value = self._read_input("Zone category (blank to clear): ")
                        if value is None:
                            continue
                        zone["category"] = value or None
                elif key == ord("t"):
                    zone = self._selected_zone()
                    if zone:
                        try:
                            low_value = self._read_input("Low-status maximum capacity fraction [0-100%]: ")
                            medium_value = self._read_input("Medium-status maximum capacity fraction [0-100%]: ")
                            if low_value is None or medium_value is None:
                                continue
                            low = float(low_value) / 100
                            medium = float(medium_value) / 100
                            if not 0 <= low < medium <= 1:
                                raise ValueError
                            zone["thresholds"] = {"low_max": low, "medium_max": medium}
                        except ValueError:
                            self.output_fn("Thresholds must satisfy 0 <= low < medium <= 100 percent.")
                elif key == ord("d"):
                    if self.selected:
                        kind, index = self.selected
                        if kind == "zone":
                            self.config["zones"].pop(index)
                        elif kind == "exclusion":
                            self.config["exclusion_regions"].pop(index)
                        else:
                            self.config["floor_boundary"] = None
                        self.selected = None
                elif key == ord("p"):
                    self._preview()
                elif key == ord("s"):
                    self._preview()
                    self._save(config_dir)
                    if self.saved:
                        break
        finally:
            if window_created:
                cv2.destroyWindow(WINDOW_NAME)
        return self.saved


def main(argv=None):
    args = parse_args(argv)
    camera_config_path(args.config_dir, args.camera_id)
    frame = load_reference_frame(args.source, args.frame_index)
    config = load_camera_config(args.config_dir, args.camera_id)
    if config is None:
        config = create_config(args.camera_id, frame)
    else:
        for warning in check_frame_compatibility(config, frame):
            print(f"WARNING: {warning}")
        config["camera_id"] = args.camera_id
    ui = ZoneAnnotationUI(frame, config)
    return 0 if ui.run(args.config_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
