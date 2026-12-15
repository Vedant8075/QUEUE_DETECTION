from pathlib import Path

import cv2


def open_video(video_path):
    """Open a video file, raising a useful error if it is missing or unreadable."""
    resolved_path = Path(video_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved_path}")

    capture = cv2.VideoCapture(str(resolved_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video: {resolved_path}")
    return capture


def get_video_properties(capture):
    """Return basic video metadata and its duration in seconds."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    return {
        "fps": fps,
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frame_count": frame_count,
        "duration_seconds": frame_count / fps if fps != 0 else 0.0,
    }


def read_first_frame(capture):
    """Read and return the first frame from an open video capture."""
    success, frame = capture.read()
    if not success:
        raise RuntimeError("Could not read the first video frame.")
    return frame
