from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.config import ROI_PATH


QUEUE_COLOR = (0, 200, 0)
SERVICE_COLOR = (255, 120, 0)


def load_rois(path=ROI_PATH):
    """Load queue and service polygons as NumPy int32 point arrays."""
    import json

    roi_path = Path(path)
    with roi_path.open("r", encoding="utf-8") as roi_file:
        roi_data = json.load(roi_file)

    queue_roi = np.asarray(roi_data["queue_roi"], dtype=np.int32)
    service_roi = np.asarray(roi_data["service_roi"], dtype=np.int32)
    if queue_roi.ndim != 2 or queue_roi.shape[1] != 2 or len(queue_roi) < 3:
        raise ValueError(f"queue_roi in {roi_path} must contain at least 3 [x, y] points.")
    if service_roi.ndim != 2 or service_roi.shape[1] != 2 or len(service_roi) < 3:
        raise ValueError(f"service_roi in {roi_path} must contain at least 3 [x, y] points.")
    return queue_roi, service_roi


def draw_rois(frame, queue_roi, service_roi):
    """Draw semi-transparent queue and service polygons and their labels."""
    overlay = frame.copy()
    polygons = (
        (queue_roi, QUEUE_COLOR, "QUEUE"),
        (service_roi, SERVICE_COLOR, "SERVICE"),
    )

    for polygon, color, label in polygons:
        points = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [points], color)
        cv2.polylines(frame, [points], True, color, 3)
        label_x, label_y = map(int, polygon[0])
        cv2.putText(
            frame,
            label,
            (label_x, max(label_y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)
    for polygon, color, _ in polygons:
        points = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [points], True, color, 3)
    return frame


def get_foot_point(x1, y1, x2, y2):
    """Return the bottom-center point of a bounding box."""
    return get_anchor_point(x1, y1, x2, y2, 1.0)


def get_anchor_point(x1, y1, x2, y2, y_fraction):
    """Return a point at the box center and selected vertical fraction."""
    x = (x1 + x2) // 2
    y = int(y1 + y_fraction * (y2 - y1))
    return (x, y)


@lru_cache(maxsize=32)
def _polygon_mask(polygon_points, frame_height, frame_width):
    """Build and cache a frame-sized mask for a fixed polygon and frame size."""
    mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
    polygon = np.asarray(polygon_points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [polygon], 1)
    return mask


def lower_body_overlap(
    x1,
    y1,
    x2,
    y2,
    polygon,
    frame_shape,
    lower_fraction=0.5,
):
    """Return the fraction of a box's lower region covered by a polygon."""
    frame_height, frame_width = frame_shape[:2]
    polygon_points = tuple(
        tuple(map(int, point)) for point in np.asarray(polygon).reshape((-1, 2))
    )
    mask = _polygon_mask(polygon_points, frame_height, frame_width)

    x_start = max(0, min(frame_width, int(x1)))
    x_end = max(0, min(frame_width, int(x2) + 1))
    y_start = max(0, min(frame_height, int(y1)))
    y_end = max(0, min(frame_height, int(y2) + 1))
    if x_end <= x_start or y_end <= y_start:
        return 0.0

    box_height = y_end - y_start
    lower_start = y_start + int((1.0 - lower_fraction) * box_height)
    lower_start = min(y_end, max(y_start, lower_start))
    lower_region = mask[lower_start:y_end, x_start:x_end]
    if lower_region.size == 0:
        return 0.0
    return float(np.count_nonzero(lower_region) / lower_region.size)


def is_point_in_polygon(point, polygon):
    """Return True when a point is inside a polygon or on its edge."""
    contour = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0
