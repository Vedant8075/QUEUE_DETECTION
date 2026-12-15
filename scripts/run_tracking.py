import argparse
from pathlib import Path
import statistics
import time

import cv2

from src.config import (
    DETECTOR_CONF,
    OUTPUT_DIRECTORY,
    TRACKING_SAMPLES_DIRECTORY,
    TRACKING_SUMMARY_DIRECTORY,
    TRACKER_CONFIG_PATH,
    VIDEO_PATH,
)
from src.drawing import draw_tracks
from src.tracking.person_tracker import PersonTracker
from src.video_io import get_video_properties, open_video


def parse_arguments():
    """Parse tracker, detector-confidence, and run-label command-line options."""
    parser = argparse.ArgumentParser(description="Run YOLO person tracking with ByteTrack.")
    parser.add_argument(
        "--tracker", default=str(TRACKER_CONFIG_PATH), help="Path to tracker YAML."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DETECTOR_CONF,
        help="YOLO confidence threshold.",
    )
    parser.add_argument("--name", default="default", help="Label used for output files.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the live preview, useful for uninterrupted batch runs.",
    )
    arguments = parser.parse_args()

    if not arguments.name or Path(arguments.name).name != arguments.name:
        parser.error("--name must be a non-empty filename label without path separators.")
    if not 0.0 <= arguments.conf <= 1.0:
        parser.error("--conf must be between 0 and 1.")
    return arguments


def format_track_list(title, tracks):
    """Format the shortest or longest track records for console and text output."""
    lines = [title]
    for track_id, frames_seen, seconds in tracks:
        lines.append(f"  ID {track_id}: {frames_seen} frames, {seconds:.2f} seconds")
    if not tracks:
        lines.append("  (none)")
    return lines


def main():
    arguments = parse_arguments()
    output_path = OUTPUT_DIRECTORY / f"tracking_{arguments.name}.mp4"
    summary_path = TRACKING_SUMMARY_DIRECTORY / f"tracking_summary_{arguments.name}.txt"
    samples_path = TRACKING_SAMPLES_DIRECTORY / arguments.name

    capture = open_video(VIDEO_PATH)
    writer = None
    display_available = not arguments.headless
    frames_processed = 0
    max_people_in_frame = 0
    total_processing_time = 0.0
    track_history = {}

    try:
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        properties = get_video_properties(capture)
        frame_size = (properties["width"], properties["height"])
        fps = properties["fps"]
        if fps <= 0:
            raise RuntimeError(f"Video has invalid FPS value: {fps}")
        samples_path.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            frame_size,
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output_path.resolve()}")

        tracker = PersonTracker(
            confidence_threshold=arguments.conf,
            tracker_config=arguments.tracker,
        )
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame_number = frames_processed + 1
            frame_start = time.perf_counter()
            tracks = tracker.track(frame)
            annotated_frame = draw_tracks(frame, tracks)
            total_processing_time += time.perf_counter() - frame_start

            writer.write(annotated_frame)
            frames_processed = frame_number
            max_people_in_frame = max(max_people_in_frame, len(tracks))

            for track in tracks:
                track_id = track["track_id"]
                if track_id not in track_history:
                    track_history[track_id] = {
                        "first_frame": frame_number,
                        "last_frame": frame_number,
                        "frames_seen": 0,
                    }
                history = track_history[track_id]
                history["last_frame"] = frame_number
                history["frames_seen"] += 1

            if frame_number % 200 == 0:
                sample_path = samples_path / f"tracking_frame_{frame_number:04d}.jpg"
                if not cv2.imwrite(str(sample_path), annotated_frame):
                    raise RuntimeError(
                        f"Could not save tracking sample: {sample_path.resolve()}"
                    )

            if frame_number % 100 == 0:
                print(f"Processed {frame_number} frames...")

            if display_available:
                try:
                    cv2.imshow(
                        f"ByteTrack {arguments.name} (press q to quit)",
                        annotated_frame,
                    )
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error as error:
                    display_available = False
                    print(f"Display unavailable; continuing to save video: {error}")

        track_lengths = [
            (track_id, history["frames_seen"], history["frames_seen"] / fps)
            for track_id, history in track_history.items()
        ]
        durations = [seconds for _, _, seconds in track_lengths]
        average_track_length = statistics.mean(durations) if durations else 0.0
        median_track_length = statistics.median(durations) if durations else 0.0
        short_tracks_under_1_second = sum(seconds < 1 for seconds in durations)
        short_tracks_under_3_seconds = sum(seconds < 3 for seconds in durations)
        average_processing_time = (
            total_processing_time / frames_processed if frames_processed else 0.0
        )
        shortest_tracks = sorted(
            track_lengths, key=lambda track: (track[1], track[0])
        )[:10]
        longest_tracks = sorted(
            track_lengths, key=lambda track: (-track[1], track[0])
        )[:10]

        summary_lines = [
            f"Run name: {arguments.name}",
            f"Tracker config: {arguments.tracker}",
            f"Detector confidence: {arguments.conf}",
            f"Total frames processed: {frames_processed}",
            f"Total unique track IDs: {len(track_history)}",
            f"Tracks shorter than 1 second: {short_tracks_under_1_second}",
            f"Tracks shorter than 3 seconds: {short_tracks_under_3_seconds}",
            f"Median track length: {median_track_length:.2f} seconds",
            f"Average track length: {average_track_length:.2f} seconds",
            f"Maximum people tracked in a single frame: {max_people_in_frame}",
            f"Average processing time per frame: {average_processing_time:.4f} seconds",
            *format_track_list("10 shortest tracks (ID, frames seen, seconds):", shortest_tracks),
            *format_track_list("10 longest tracks (ID, frames seen, seconds):", longest_tracks),
            f"Tracked video saved to: {output_path}",
            f"Tracking samples saved to: {samples_path}",
        ]
        summary_text = "\n".join(summary_lines)
        print(summary_text)
        summary_path.write_text(summary_text + "\n", encoding="utf-8")
        print(f"Summary saved to: {summary_path}")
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
