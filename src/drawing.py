import cv2

from src.roi.roi_utils import draw_rois, load_rois


def draw_detections(frame, detections):
    """Draw person boxes, confidence labels, and the total count on a frame."""
    for detection in detections:
        x1 = detection["x1"]
        y1 = detection["y1"]
        x2 = detection["x2"]
        y2 = detection["y2"]
        label = f"person {detection['confidence']:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    cv2.putText(
        frame,
        f"Persons: {len(detections)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    return frame


def draw_tracks(frame, tracks):
    """Draw each tracked person with a repeatable color and ID label."""
    for track in tracks:
        track_id = track["track_id"]
        color = (
            (track_id * 37) % 256,
            (track_id * 17 + 85) % 256,
            (track_id * 29 + 170) % 256,
        )
        x1 = track["x1"]
        y1 = track["y1"]
        x2 = track["x2"]
        y2 = track["y2"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"ID {track_id}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    cv2.putText(
        frame,
        f"Tracked: {len(tracks)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    return frame


def draw_counting_overlay(
    frame,
    per_person_results,
    queue_count,
    service_count,
    queue_roi=None,
    service_roi=None,
):
    """Draw ROI polygons, tracked boxes, anchors and current per-ROI counts."""
    if queue_roi is None or service_roi is None:
        queue_roi, service_roi = load_rois()
    frame = draw_rois(frame, queue_roi, service_roi)
    region_colors = {
        "queue": (0, 255, 0),
        "service": (255, 0, 0),
        "none": (0, 0, 255),
    }

    for person in per_person_results:
        x1, y1, x2, y2 = person["box"]
        x, y = person["anchor_point"]
        color = (
            (0, 255, 255)
            if not person["eligible"]
            else region_colors[person["region"]]
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (x, y), 7, color, -1)
        label = f"ID {person['track_id']}"
        if not person["eligible"]:
            label += f" age {person['age_frames']}f"
        else:
            overlap = (
                person["service_overlap"]
                if person["region"] == "service"
                else person["queue_overlap"]
                if person["region"] == "queue"
                else max(person["queue_overlap"], person["service_overlap"])
            )
            label += f" {overlap:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
        if (x1, y1) != (x, y):
            cv2.circle(frame, (x, y), 7, color, -1)

    cv2.putText(
        frame,
        f"Queue: {queue_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Service: {service_count}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2,
    )
    return frame
