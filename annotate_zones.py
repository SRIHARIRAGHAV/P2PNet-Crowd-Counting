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
    create_config,
    load_camera_config,
    normalize_polygon,
    points_in_polygon,
    save_camera_config,
    validate_config,
    validate_polygon,
    zone_overlaps,
)


MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = MODEL_ROOT / "configs" / "cameras"
WINDOW_NAME = "P2PNet Camera Zone Annotation"
COLORS = ((40, 220, 40), (255, 170, 30), (220, 80, 240), (30, 210, 230), (255, 90, 90))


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
    def __init__(self, frame, config):
        self.frame = frame.copy()
        self.height, self.width = frame.shape[:2]
        self.config = copy.deepcopy(config)
        self.scale = min(1.0, 1280 / self.width, 720 / self.height)
        self.display_size = (
            max(1, round(self.width * self.scale)),
            max(1, round(self.height * self.scale)),
        )
        self.drawing_kind = None
        self.drawing = []
        self.calibration_mode = False
        self.calibration_points = []
        self.selected = None
        self.drag = None
        self.moving = False
        self.saved = False

    def _to_image(self, x, y):
        return (
            min(self.width - 1, max(0, round(x / self.scale))),
            min(self.height - 1, max(0, round(y / self.scale))),
        )

    def _to_normalized(self, x, y):
        return [x / self.width, y / self.height]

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
        image_x, image_y = self._to_image(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.calibration_mode:
                self.calibration_points.append(self._to_normalized(image_x, image_y))
                return
            if self.drawing_kind:
                self.drawing.append((image_x, image_y))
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
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None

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
        for point in self.calibration_points:
            cv2.circle(
                display,
                (round(point[0] * self.width * self.scale), round(point[1] * self.height * self.scale)),
                5,
                (0, 255, 255),
                -1,
            )
        help_lines = (
            "z zone | x exclusion | f floor | g ground refs | Enter finish | "
            "click select / drag vertex | m move",
            "n rename | c capacity | k category | t thresholds | d delete | u undo | p preview | s save | q quit",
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
        cv2.polylines(display, [points], True, color, 3 if selected else 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(display, tuple(point), 4, color, -1, cv2.LINE_AA)
        x, y = points[0]
        cv2.putText(display, label, (int(x), max(18, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    def _finish_polygon(self):
        if not self.drawing_kind:
            return
        if len(self.drawing) < 3:
            print("A polygon needs at least three vertices.")
            return
        polygon = normalize_polygon(self.drawing, self.width, self.height)
        try:
            validate_polygon(polygon)
        except ValueError as error:
            print(f"Invalid polygon: {error}")
            self.drawing = []
            self.drawing_kind = None
            return
        if self.drawing_kind == "zone":
            name = input("Zone name: ").strip()
            if not name or any(zone["name"] == name for zone in self.config["zones"]):
                print("Zone name must be non-empty and unique.")
                return
            try:
                capacity = int(input("Maximum occupancy capacity (positive integer): ").strip())
            except ValueError:
                print("Capacity must be a positive integer.")
                return
            if capacity < 1:
                print("Capacity must be a positive integer.")
                return
            category = input("Optional category (blank for none): ").strip() or None
            self.config["zones"].append({
                "name": name,
                "polygon": polygon,
                "capacity": capacity,
                "category": category,
                "thresholds": copy.deepcopy(DEFAULT_THRESHOLDS),
            })
            self.selected = ("zone", len(self.config["zones"]) - 1)
        elif self.drawing_kind == "exclusion":
            name = input("Exclusion region name: ").strip() or f"Exclusion {len(self.config['exclusion_regions']) + 1}"
            self.config["exclusion_regions"].append({"name": name, "polygon": polygon})
            self.selected = ("exclusion", len(self.config["exclusion_regions"]) - 1)
        else:
            self.config["floor_boundary"] = polygon
            self.selected = ("floor", 0)
        self.drawing = []
        self.drawing_kind = None

    def _finish_calibration(self):
        if len(self.calibration_points) < 4:
            print("Ground-plane calibration needs at least four image reference points.")
            return
        ground_points = []
        for index in range(len(self.calibration_points)):
            while True:
                value = input(f"Ground-plane x,y for reference point {index + 1}: ").strip()
                try:
                    x_value, y_value = (float(part.strip()) for part in value.split(","))
                    if not np.isfinite([x_value, y_value]).all():
                        raise ValueError
                    ground_points.append([x_value, y_value])
                    break
                except ValueError:
                    print("Enter two finite numeric coordinates separated by a comma.")
        previous_calibration = copy.deepcopy(self.config.get("ground_calibration"))
        self.config["ground_calibration"] = {
            "image_points": self.calibration_points,
            "ground_points": ground_points,
        }
        try:
            validate_config(self.config)
        except ValueError as error:
            self.config["ground_calibration"] = previous_calibration
            print(f"Calibration rejected: {error}")
        self.calibration_points = []
        self.calibration_mode = False

    def _selected_zone(self):
        if self.selected and self.selected[0] == "zone":
            return self.config["zones"][self.selected[1]]
        print("Select a zone by clicking inside its polygon first.")
        return None

    def _preview(self):
        overlaps = zone_overlaps(self.config)
        print(json.dumps(self.config, indent=2))
        if overlaps:
            print("WARNING: overlapping zones detected: " + ", ".join(f"{a} / {b}" for a, b in overlaps))
            print("Assignment policy: each prediction goes to the first matching zone in saved configuration order.")
        else:
            print("No overlapping zones detected.")
        if self.config.get("ground_calibration"):
            print("Ground-plane homography is configured; P2PNet head points remain an approximate ground-position proxy.")
        else:
            print("No ground calibration: assignment uses image-coordinate polygons.")

    def _save(self, config_dir):
        overlaps = zone_overlaps(self.config)
        if overlaps:
            print("WARNING: overlapping zones: " + ", ".join(f"{a} / {b}" for a, b in overlaps))
            print("The first matching zone in configuration order receives each prediction.")
        if self.config.get("ground_calibration") is None:
            print("WARNING: no ground calibration; image-coordinate counting is approximate.")
        answer = input("Save this complete configuration? [y/N]: ").strip().lower()
        if answer != "y":
            return
        self.config["reference_frame"] = {
            "width": self.width,
            "height": self.height,
            "signature": create_config(self.config["camera_id"], self.frame)["reference_frame"]["signature"],
        }
        try:
            path = save_camera_config(config_dir, self.config)
        except ValueError as error:
            print(f"Configuration was not saved: {error}")
            return
        self.saved = True
        print(f"Saved camera configuration: {path}")

    def run(self, config_dir):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, *self.display_size)
        cv2.setMouseCallback(WINDOW_NAME, self._mouse)
        while True:
            cv2.imshow(WINDOW_NAME, self._draw())
            key = cv2.waitKey(25) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key == ord("z"):
                self.drawing_kind, self.drawing = "zone", []
                print("Click zone vertices, then press Enter.")
            elif key == ord("x"):
                self.drawing_kind, self.drawing = "exclusion", []
                print("Click exclusion vertices, then press Enter.")
            elif key == ord("f"):
                self.drawing_kind, self.drawing = "floor", []
                print("Click floor-boundary vertices, then press Enter.")
            elif key == ord("g"):
                if self.calibration_mode:
                    if len(self.calibration_points) < 4:
                        print("Mark at least four reference points before finishing calibration.")
                    else:
                        self.calibration_mode = False
                        self._finish_calibration()
                else:
                    self.calibration_points = []
                    self.calibration_mode = True
                    print("Click at least four known ground reference locations, then press Enter.")
            elif key in (10, 13):
                if self.calibration_mode:
                    if len(self.calibration_points) >= 4:
                        self.calibration_mode = False
                        self._finish_calibration()
                    else:
                        print("Mark at least four reference points before finishing calibration.")
                else:
                    self._finish_polygon()
            elif key == ord("u"):
                if self.drawing:
                    self.drawing.pop()
                elif self.calibration_points:
                    self.calibration_points.pop()
            elif key == ord("m"):
                self.moving = not self.moving
                print(f"Polygon move mode {'enabled' if self.moving else 'disabled'}; otherwise drag a vertex.")
            elif key == ord("n"):
                zone = self._selected_zone()
                if zone:
                    name = input("New zone name: ").strip()
                    if name and all(item is zone or item["name"] != name for item in self.config["zones"]):
                        zone["name"] = name
            elif key == ord("c"):
                zone = self._selected_zone()
                if zone:
                    try:
                        capacity = int(input("New capacity (positive integer): ").strip())
                        if capacity < 1:
                            raise ValueError
                        zone["capacity"] = capacity
                    except ValueError:
                        print("Capacity must be a positive integer.")
            elif key == ord("k"):
                zone = self._selected_zone()
                if zone:
                    value = input("Zone category (blank to clear): ").strip()
                    zone["category"] = value or None
            elif key == ord("t"):
                zone = self._selected_zone()
                if zone:
                    try:
                        low = float(input("Low-status maximum capacity fraction [0-100%]: ").strip()) / 100
                        medium = float(input("Medium-status maximum capacity fraction [0-100%]: ").strip()) / 100
                        if not 0 <= low < medium <= 1:
                            raise ValueError
                        zone["thresholds"] = {"low_max": low, "medium_max": medium}
                    except ValueError:
                        print("Thresholds must satisfy 0 <= low < medium <= 100 percent.")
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
        cv2.destroyWindow(WINDOW_NAME)
        return self.saved


def main(argv=None):
    args = parse_args(argv)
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
