"""Shared paths and production settings for the project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = PROJECT_ROOT / "data" / "raw" / "new_video.mp4"
MODEL_PATH = PROJECT_ROOT / "models" / "yolov8s.pt"
TRACKER_CONFIG_PATH = PROJECT_ROOT / "configs" / "bytetrack_final.yaml"
ROI_PATH = PROJECT_ROOT / "configs" / "roi.json"

DETECTOR_CONF = 0.1
MIN_TRACK_AGE_SECONDS = 1.0
OVERLAP_THRESHOLD = 0.5
OVERLAP_LOWER_FRACTION = 0.5

OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs"
DETECTIONS_VIDEO_PATH = OUTPUT_DIRECTORY / "detections.mp4"
TRACKING_VIDEO_PATH = OUTPUT_DIRECTORY / "tracking.mp4"
COUNTING_VIDEO_PATH = OUTPUT_DIRECTORY / "counting.mp4"
TRACKING_SUMMARY_DIRECTORY = OUTPUT_DIRECTORY
FIRST_FRAME_PATH = OUTPUT_DIRECTORY / "first_frame.jpg"
ROI_PREVIEW_PATH = OUTPUT_DIRECTORY / "roi_preview.jpg"
COUNTING_SAMPLES_DIRECTORY = OUTPUT_DIRECTORY / "counting_samples"
TRACKING_SAMPLES_DIRECTORY = OUTPUT_DIRECTORY / "tracking_samples"
FRAME_COUNTS_PATH = PROJECT_ROOT / "data" / "processed" / "frame_counts.csv"
OBSERVATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "observations.csv"
ANALYSIS_OUTPUT_DIRECTORY = OUTPUT_DIRECTORY / "analysis"
