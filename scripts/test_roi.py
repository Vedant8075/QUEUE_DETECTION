import argparse
from pathlib import Path

import cv2

from src.config import ROI_PREVIEW_PATH, VIDEO_PATH
from src.roi.roi_utils import (
    draw_rois,
    get_foot_point,
    is_point_in_polygon,
    load_rois,
)


def main():
    """Draw saved ROIs on a video frame and report a sample foot-point test."""
    parser = argparse.ArgumentParser(description="Preview and test saved ROI polygons.")
    parser.add_argument("--video", default=str(VIDEO_PATH), help="Video file path.")
    parser.add_argument(
        "--frame", type=int, default=200, help="Zero-based video frame index."
    )
    parser.add_argument(
        "--box",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Sample bounding box, in original-frame pixel coordinates.",
    )
    arguments = parser.parse_args()
    if arguments.frame < 0:
        parser.error("--frame must be zero or greater.")

    queue_roi, service_roi = load_rois()
    capture = cv2.VideoCapture(str(Path(arguments.video).expanduser().resolve()))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {Path(arguments.video).resolve()}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, arguments.frame)
        success, frame = capture.read()
    finally:
        capture.release()
    if not success:
        raise RuntimeError(f"Could not read video frame {arguments.frame}.")

    frame_height, frame_width = frame.shape[:2]
    if arguments.box:
        sample_box = tuple(arguments.box)
    else:
        sample_box = (
            frame_width // 2 - 25,
            frame_height // 2 - 50,
            frame_width // 2 + 25,
            frame_height // 2,
        )
    foot_point = get_foot_point(*sample_box)
    queue_contains_point = is_point_in_polygon(foot_point, queue_roi)
    service_contains_point = is_point_in_polygon(foot_point, service_roi)

    preview = draw_rois(frame, queue_roi, service_roi)
    cv2.rectangle(
        preview,
        (sample_box[0], sample_box[1]),
        (sample_box[2], sample_box[3]),
        (255, 255, 255),
        2,
    )
    cv2.circle(preview, foot_point, 6, (0, 0, 255), -1)
    output_path = ROI_PREVIEW_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), preview):
        raise RuntimeError(f"Could not save ROI preview to {output_path.resolve()}")

    print(f"Queue ROI coordinates: {queue_roi.tolist()}")
    print(f"Service ROI coordinates: {service_roi.tolist()}")
    print(f"Sample box (x1, y1, x2, y2): {sample_box}")
    print(f"Sample foot point: {foot_point}")
    print(f"Sample foot point inside/on queue ROI: {queue_contains_point}")
    print(f"Sample foot point inside/on service ROI: {service_contains_point}")
    print(f"ROI preview saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
