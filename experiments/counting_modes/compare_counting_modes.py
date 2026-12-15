import csv
import heapq
import math
from pathlib import Path

import cv2

from src.config import (
    DETECTOR_CONF,
    MODEL_PATH,
    ROI_PATH,
    TRACKER_CONFIG_PATH,
    VIDEO_PATH,
)
from experiments.counting_modes.legacy_counter import (
    COUNTING_MODES,
    MIN_TRACK_AGE_SECONDS,
    TrackAgeBook,
    count_people_in_rois,
)
from src.drawing import draw_counting_overlay
from src.roi.roi_utils import load_rois
from src.tracking.person_tracker import PersonTracker
from src.video_io import get_video_properties, open_video


EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
CSV_PATH = EXPERIMENT_DIRECTORY / "counting_mode_comparison.csv"
SAMPLES_DIRECTORY = EXPERIMENT_DIRECTORY / "samples"
SAMPLE_COUNT = 3


def main():
    """Compare counting modes over one tracker pass through the video."""
    capture = open_video(VIDEO_PATH)
    sample_heap = []
    frames_processed = 0

    try:
        properties = get_video_properties(capture)
        fps = properties["fps"]
        if fps <= 0:
            raise RuntimeError(f"Video has invalid FPS value: {fps}")
        min_age_frames = math.ceil(MIN_TRACK_AGE_SECONDS * fps)
        queue_roi, service_roi = load_rois(ROI_PATH)
        tracker = PersonTracker(
            model_path=MODEL_PATH,
            confidence_threshold=DETECTOR_CONF,
            tracker_config=TRACKER_CONFIG_PATH,
        )
        track_ages = TrackAgeBook()
        totals = {
            mode: {"queue": 0, "service": 0, "max_queue": 0, "max_service": 0}
            for mode in COUNTING_MODES
        }
        differing_frames = {mode: 0 for mode in COUNTING_MODES}

        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        SAMPLES_DIRECTORY.mkdir(parents=True, exist_ok=True)
        fieldnames = ["frame_index", "video_time_ms", "total_tracked"]
        for mode in COUNTING_MODES:
            fieldnames.extend((f"{mode}_queue_count", f"{mode}_service_count"))

        with CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            csv_writer.writeheader()

            while True:
                success, frame = capture.read()
                if not success:
                    break

                frame_index = frames_processed
                video_time_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                tracks = tracker.track(frame)
                track_ages.update(tracks)
                mode_results = {}
                row = {
                    "frame_index": frame_index,
                    "video_time_ms": video_time_ms,
                    "total_tracked": len(tracks),
                }

                for mode in COUNTING_MODES:
                    queue_count, service_count, people = count_people_in_rois(
                        tracks,
                        queue_roi,
                        service_roi,
                        track_ages,
                        min_age_frames,
                        counting_mode=mode,
                        frame_shape=frame.shape,
                    )
                    mode_results[mode] = {
                        "queue": queue_count,
                        "service": service_count,
                        "people": people,
                    }
                    mode_totals = totals[mode]
                    mode_totals["queue"] += queue_count
                    mode_totals["service"] += service_count
                    mode_totals["max_queue"] = max(
                        mode_totals["max_queue"], queue_count
                    )
                    mode_totals["max_service"] = max(
                        mode_totals["max_service"], service_count
                    )
                    row[f"{mode}_queue_count"] = queue_count
                    row[f"{mode}_service_count"] = service_count

                foot_counts = (
                    mode_results["foot"]["queue"],
                    mode_results["foot"]["service"],
                )
                frame_disagreement = 0
                for mode in COUNTING_MODES:
                    counts = (
                        mode_results[mode]["queue"],
                        mode_results[mode]["service"],
                    )
                    differs = counts != foot_counts
                    differing_frames[mode] += int(differs)
                    if mode != "foot":
                        frame_disagreement += (
                            abs(counts[0] - foot_counts[0])
                            + abs(counts[1] - foot_counts[1])
                        )

                csv_writer.writerow(row)
                frames_processed += 1

                if frame_disagreement:
                    sample = (
                        frame_index,
                        frame.copy(),
                        mode_results,
                        frame_disagreement,
                    )
                    item = (frame_disagreement, -frame_index, sample)
                    if len(sample_heap) < SAMPLE_COUNT:
                        heapq.heappush(sample_heap, item)
                    elif item[:2] > sample_heap[0][:2]:
                        heapq.heapreplace(sample_heap, item)

                if frames_processed % 100 == 0:
                    print(f"Processed {frames_processed} frames...")

        print(f"Total frames processed: {frames_processed}")
        print(
            "Mode | Average queue | Maximum queue | Average service | "
            "Maximum service | Frames differing from foot"
        )
        for mode in COUNTING_MODES:
            mode_totals = totals[mode]
            average_queue = (
                mode_totals["queue"] / frames_processed if frames_processed else 0.0
            )
            average_service = (
                mode_totals["service"] / frames_processed if frames_processed else 0.0
            )
            print(
                f"{mode} | {average_queue:.2f} | {mode_totals['max_queue']} | "
                f"{average_service:.2f} | {mode_totals['max_service']} | "
                f"{differing_frames[mode]}"
            )

        sorted_samples = sorted(sample_heap, key=lambda item: (-item[0], -item[1]))
        for rank, (score, _, sample) in enumerate(sorted_samples, start=1):
            frame_index, frame, mode_results, _ = sample
            display_mode = "overlap"
            selected = mode_results[display_mode]
            annotated = draw_counting_overlay(
                frame,
                selected["people"],
                selected["queue"],
                selected["service"],
                queue_roi,
                service_roi,
            )
            cv2.putText(
                annotated,
                f"Mode disagreement score: {score}",
                (10, annotated.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            sample_path = (
                SAMPLES_DIRECTORY
                / f"disagreement_{rank}_frame_{frame_index:04d}.jpg"
            )
            if not cv2.imwrite(str(sample_path), annotated):
                raise RuntimeError(f"Could not save comparison sample: {sample_path.resolve()}")
            print(f"Disagreement sample saved to: {sample_path.resolve()}")

        print(f"Comparison CSV saved to: {CSV_PATH.resolve()}")
        print(f"Disagreement samples saved to: {SAMPLES_DIRECTORY.resolve()}")
    finally:
        capture.release()


if __name__ == "__main__":
    main()
