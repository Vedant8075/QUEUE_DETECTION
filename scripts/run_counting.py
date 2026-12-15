import argparse
import csv
import math

import cv2

from src.analytics.counter import (
    TrackAgeBook,
    count_people_in_rois,
)
from src.config import (
    COUNTING_SAMPLES_DIRECTORY,
    COUNTING_VIDEO_PATH,
    DETECTOR_CONF,
    FRAME_COUNTS_PATH,
    MIN_TRACK_AGE_SECONDS,
    MODEL_PATH,
    OVERLAP_LOWER_FRACTION,
    OVERLAP_THRESHOLD,
    ROI_PATH,
    TRACKER_CONFIG_PATH,
    VIDEO_PATH,
)
from src.drawing import draw_counting_overlay
from src.roi.roi_utils import load_rois
from src.tracking.person_tracker import PersonTracker
from src.video_io import get_video_properties, open_video


def parse_arguments():
    """Parse optional display settings for uninterrupted batch processing."""
    parser = argparse.ArgumentParser(description="Count current people inside each ROI.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the live preview so processing continues to the end of the video.",
    )
    return parser.parse_args()


def main():
    """Track people and record their current membership in each ROI per frame."""
    arguments = parse_arguments()
    print("Counting settings:")
    print(f"  model: {MODEL_PATH}")
    print(f"  tracker config: {TRACKER_CONFIG_PATH}")
    print(f"  detector confidence: {DETECTOR_CONF}")
    print(f"  overlap threshold: {OVERLAP_THRESHOLD}")
    print(f"  lower-body fraction: {OVERLAP_LOWER_FRACTION}")
    print(f"  minimum track age: {MIN_TRACK_AGE_SECONDS} seconds")

    capture = open_video(VIDEO_PATH)
    writer = None
    display_available = not arguments.headless
    frames_processed = 0
    last_video_time_ms = 0.0
    queue_counts = []
    service_counts = []
    visible_excl_service_counts = []
    zero_queue_frames = 0

    try:
        properties = get_video_properties(capture)
        fps = properties["fps"]
        if fps <= 0:
            raise RuntimeError(f"Video has invalid FPS value: {fps}")
        frame_size = (properties["width"], properties["height"])
        min_age_frames = math.ceil(MIN_TRACK_AGE_SECONDS * fps)
        print(f"  minimum track age: {min_age_frames} frames at {fps:.3f} FPS")
        queue_roi, service_roi = load_rois(ROI_PATH)

        COUNTING_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(COUNTING_VIDEO_PATH),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            frame_size,
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"Could not create output video: {COUNTING_VIDEO_PATH.resolve()}"
            )

        COUNTING_SAMPLES_DIRECTORY.mkdir(parents=True, exist_ok=True)
        FRAME_COUNTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tracker = PersonTracker(
            model_path=MODEL_PATH,
            confidence_threshold=DETECTOR_CONF,
            tracker_config=TRACKER_CONFIG_PATH,
        )
        track_ages = TrackAgeBook()

        with FRAME_COUNTS_PATH.open("w", newline="", encoding="utf-8") as csv_file:
            fieldnames = [
                "frame_index",
                "video_time_ms",
                "queue_count",
                "service_count",
                "visible_excl_service",
                "total_tracked",
            ]
            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            csv_writer.writeheader()

            while True:
                success, frame = capture.read()
                if not success:
                    break

                frame_index = frames_processed
                last_video_time_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                tracks = tracker.track(frame)
                track_ages.update(tracks)
                (
                    queue_count,
                    service_count,
                    visible_excl_service,
                    per_person_results,
                ) = count_people_in_rois(
                    tracks,
                    queue_roi,
                    service_roi,
                    track_ages,
                    min_age_frames,
                    frame_shape=frame.shape,
                )
                annotated_frame = draw_counting_overlay(
                    frame,
                    per_person_results,
                    queue_count,
                    service_count,
                    queue_roi,
                    service_roi,
                )

                writer.write(annotated_frame)
                queue_counts.append(queue_count)
                service_counts.append(service_count)
                visible_excl_service_counts.append(visible_excl_service)
                if queue_count == 0:
                    zero_queue_frames += 1

                csv_writer.writerow(
                    {
                        "frame_index": frame_index,
                        "video_time_ms": last_video_time_ms,
                        "queue_count": queue_count,
                        "service_count": service_count,
                        "visible_excl_service": visible_excl_service,
                        "total_tracked": len(tracks),
                    }
                )
                frames_processed += 1

                if frames_processed % 150 == 0:
                    sample_path = (
                        COUNTING_SAMPLES_DIRECTORY
                        / f"counting_frame_{frames_processed:04d}.jpg"
                    )
                    if not cv2.imwrite(str(sample_path), annotated_frame):
                        raise RuntimeError(
                            f"Could not save counting sample: {sample_path.resolve()}"
                        )

                if frames_processed % 100 == 0:
                    print(f"Processed {frames_processed} frames...")

                if display_available:
                    try:
                        cv2.imshow("Live ROI counting (press q to quit)", annotated_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error as error:
                        display_available = False
                        print(
                            "Display unavailable; continuing to save output: "
                            f"{error}"
                        )

        nominal_duration_ms = (
            properties["frame_count"] / fps * 1000
            if properties["frame_count"] > 0
            else 0.0
        )
        timestamp_difference_ms = last_video_time_ms - nominal_duration_ms
        average_queue_count = (
            sum(queue_counts) / frames_processed if frames_processed else 0.0
        )
        maximum_queue_count = max(queue_counts, default=0)
        average_service_count = (
            sum(service_counts) / frames_processed if frames_processed else 0.0
        )
        maximum_service_count = max(service_counts, default=0)
        average_visible_excl_service = (
            sum(visible_excl_service_counts) / frames_processed
            if frames_processed
            else 0.0
        )
        maximum_visible_excl_service = max(
            visible_excl_service_counts, default=0
        )

        print(f"Total frames processed: {frames_processed}")
        print(
            f"Last frame video_time_ms: {last_video_time_ms:.3f}; "
            f"nominal frame_count/fps duration: {nominal_duration_ms:.3f} ms; "
            f"difference: {timestamp_difference_ms:.3f} ms"
        )
        print(
            f"Queue count average: {average_queue_count:.2f}; "
            f"maximum: {maximum_queue_count}"
        )
        print(
            f"Service count average: {average_service_count:.2f}; "
            f"maximum: {maximum_service_count}"
        )
        print(
            "Footfall (visible_excl_service) average: "
            f"{average_visible_excl_service:.2f}; "
            f"maximum: {maximum_visible_excl_service}"
        )
        print(f"Frames with queue_count == 0: {zero_queue_frames}")
        print(f"Counting video saved to: {COUNTING_VIDEO_PATH.resolve()}")
        print(f"Counting samples saved to: {COUNTING_SAMPLES_DIRECTORY.resolve()}")
        print(f"Frame counts CSV saved to: {FRAME_COUNTS_PATH.resolve()}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error as error:
            print(f"Could not close display windows: {error}")


if __name__ == "__main__":
    main()
