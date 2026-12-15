import argparse
import json
from pathlib import Path
import tkinter

import cv2
import numpy as np

from src.config import ROI_PATH, VIDEO_PATH
from src.roi.roi_utils import draw_rois

WINDOW_NAME = "ROI Polygon Picker"
POLYGON_NAMES = ("queue_roi", "service_roi")
POLYGON_COLORS = ((0, 200, 0), (255, 120, 0))


def get_display_size():
    """Return screen dimensions, excluding a margin for the desktop window frame."""
    root = tkinter.Tk()
    root.withdraw()
    screen_size = (root.winfo_screenwidth(), root.winfo_screenheight())
    root.destroy()
    return max(1, screen_size[0] - 100), max(1, screen_size[1] - 160)


def render_picker_frame(frame, polygons, current_points, current_index):
    """Render saved and in-progress polygons on a copy of the source frame."""
    rendered = frame.copy()
    if all(len(polygon) >= 3 for polygon in polygons):
        rendered = draw_rois(
            rendered,
            np.asarray(polygons[0], dtype=np.int32),
            np.asarray(polygons[1], dtype=np.int32),
        )
    else:
        overlay = rendered.copy()
        for index, polygon in enumerate(polygons):
            if len(polygon) >= 3:
                points = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [points], POLYGON_COLORS[index])
                cv2.polylines(
                    rendered, [points], True, POLYGON_COLORS[index], 3, cv2.LINE_AA
                )
                cv2.putText(
                    rendered,
                    POLYGON_NAMES[index].replace("_", " ").upper(),
                    tuple(polygon[0]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    POLYGON_COLORS[index],
                    2,
                )
            elif polygon:
                cv2.polylines(
                    rendered,
                    [np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))],
                    False,
                    POLYGON_COLORS[index],
                    2,
                    cv2.LINE_AA,
                )
            for point in polygon:
                cv2.circle(rendered, tuple(point), 5, POLYGON_COLORS[index], -1)
        cv2.addWeighted(overlay, 0.25, rendered, 0.75, 0, dst=rendered)

    if current_points:
        overlay = rendered.copy()
        points = np.asarray(current_points, dtype=np.int32).reshape((-1, 1, 2))
        if len(current_points) >= 3:
            cv2.fillPoly(overlay, [points], POLYGON_COLORS[current_index])
        cv2.addWeighted(overlay, 0.25, rendered, 0.75, 0, dst=rendered)
        cv2.polylines(
            rendered,
            [points],
            False,
            POLYGON_COLORS[current_index],
            2,
            cv2.LINE_AA,
        )
        for point in current_points:
            cv2.circle(rendered, tuple(point), 5, POLYGON_COLORS[current_index], -1)

    return rendered


def main():
    """Display a selected video frame and interactively save two ROI polygons."""
    parser = argparse.ArgumentParser(description="Select queue and service ROI polygons.")
    parser.add_argument("--video", default=str(VIDEO_PATH), help="Video file path.")
    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Zero-based video frame index to draw polygons on.",
    )
    arguments = parser.parse_args()
    if arguments.frame < 0:
        parser.error("--frame must be zero or greater.")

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
    screen_width, screen_height = get_display_size()
    scale = min(1.0, screen_width / frame_width, screen_height / frame_height)
    display_width = max(1, round(frame_width * scale))
    display_height = max(1, round(frame_height * scale))
    scale_x = display_width / frame_width
    scale_y = display_height / frame_height

    saved_rois_path = ROI_PATH
    polygons = [[], []]
    if saved_rois_path.is_file():
        saved_roi_data = json.loads(saved_rois_path.read_text(encoding="utf-8"))
        if (
            saved_roi_data.get("frame_width") == frame_width
            and saved_roi_data.get("frame_height") == frame_height
        ):
            polygons = [
                saved_roi_data.get("queue_roi", []),
                saved_roi_data.get("service_roi", []),
            ]
            if any(len(polygon) < 3 for polygon in polygons):
                polygons = [[], []]

    current_points = []
    current_index = (
        len(POLYGON_NAMES)
        if all(len(polygon) >= 3 for polygon in polygons)
        else 0
    )
    message = (
        "Existing ROIs loaded. Press c to redraw both polygons."
        if current_index == len(POLYGON_NAMES)
        else "Click to place polygon vertices."
    )
    saved = False

    def handle_mouse(event, display_x, display_y, flags, callback_data):
        nonlocal message
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if current_index >= len(POLYGON_NAMES):
            message = "Both polygons are complete; press s to save."
            return
        original_x = min(frame_width - 1, max(0, round(display_x / scale_x)))
        original_y = min(frame_height - 1, max(0, round(display_y / scale_y)))
        current_points.append([original_x, original_y])
        message = f"Added original-frame point ({original_x}, {original_y})."

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, display_width, display_height)
    cv2.setMouseCallback(WINDOW_NAME, handle_mouse)
    print(
        "Picker controls: click=add point, u=undo, r=reset current polygon, "
        "n=finish polygon, c=clear both and redraw, s=save, q=cancel."
    )

    try:
        while True:
            rendered = render_picker_frame(
                frame, polygons, current_points, current_index
            )
            display_frame = cv2.resize(
                rendered, (display_width, display_height), interpolation=cv2.INTER_AREA
            )
            cv2.setWindowTitle(
                WINDOW_NAME,
                f"Frame {arguments.frame} | click add | u undo | r reset | "
                f"n next | c redraw both | s save | q cancel | {message}",
            )
            cv2.imshow(WINDOW_NAME, display_frame)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("u"):
                if current_points:
                    point = current_points.pop()
                    message = f"Undid point ({point[0]}, {point[1]})."
                else:
                    message = "There is no current point to undo."
            elif key == ord("r"):
                current_points.clear()
                message = "Reset the current polygon."
            elif key == ord("c"):
                polygons = [[], []]
                current_points = []
                current_index = 0
                message = "Cleared both polygons; draw queue_roi first."
            elif key == ord("n"):
                if current_index >= len(POLYGON_NAMES):
                    message = "Both polygons are complete; press s to save."
                elif len(current_points) < 3:
                    message = "A polygon needs at least 3 points before continuing."
                else:
                    polygons[current_index] = current_points
                    current_points = []
                    current_index += 1
                    message = (
                        f"Finished {POLYGON_NAMES[current_index - 1]}."
                        if current_index == len(POLYGON_NAMES)
                        else "Finished queue_roi; now draw service_roi."
                    )
            elif key == ord("s"):
                if current_index != len(POLYGON_NAMES) or current_points:
                    message = "Finish both polygons with at least 3 points before saving."
                elif any(len(polygon) < 3 for polygon in polygons):
                    message = "Both polygons need at least 3 points before saving."
                else:
                    saved = True
                    break
            elif key == ord("q"):
                break

    finally:
        cv2.destroyWindow(WINDOW_NAME)

    if not saved:
        print("ROI selection cancelled; no file was saved.")
        return

    output_path = ROI_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    roi_data = {
        "frame_width": frame_width,
        "frame_height": frame_height,
        "queue_roi": polygons[0],
        "service_roi": polygons[1],
    }
    output_path.write_text(json.dumps(roi_data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved ROI polygons to: {output_path.resolve()}")
    print(json.dumps(roi_data, indent=2))


if __name__ == "__main__":
    main()
