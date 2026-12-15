import time

import cv2

from src.config import DETECTIONS_VIDEO_PATH, VIDEO_PATH
from src.detection.person_detector import PersonDetector
from src.drawing import draw_detections
from src.video_io import get_video_properties, open_video


def main():
    DETECTIONS_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    capture = open_video(VIDEO_PATH)
    writer = None
    display_available = True
    frames_processed = 0
    total_persons = 0
    maximum_persons = 0
    total_processing_time = 0.0
    detector = PersonDetector()

    try:
        properties = get_video_properties(capture)
        frame_size = (properties["width"], properties["height"])
        writer = cv2.VideoWriter(
            str(DETECTIONS_VIDEO_PATH),
            cv2.VideoWriter_fourcc(*"mp4v"),
            properties["fps"],
            frame_size,
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"Could not create output video: {DETECTIONS_VIDEO_PATH.resolve()}"
            )

        while True:
            success, frame = capture.read()
            if not success:
                break

            frame_start = time.perf_counter()
            detections = detector.detect(frame)
            annotated_frame = draw_detections(frame, detections)
            total_processing_time += time.perf_counter() - frame_start

            writer.write(annotated_frame)
            frames_processed += 1
            person_count = len(detections)
            total_persons += person_count
            maximum_persons = max(maximum_persons, person_count)

            if frames_processed % 100 == 0:
                print(f"Processed {frames_processed} frames...")

            if display_available:
                try:
                    cv2.imshow("YOLOv8 Person Detection (press q to quit)", annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error as error:
                    display_available = False
                    print(f"Display unavailable; continuing to save video: {error}")

        average_persons = total_persons / frames_processed if frames_processed else 0.0
        average_processing_time = (
            total_processing_time / frames_processed if frames_processed else 0.0
        )
        print(f"Total frames processed: {frames_processed}")
        print(f"Average persons per frame: {average_persons:.2f}")
        print(f"Maximum persons in one frame: {maximum_persons}")
        print(f"Average processing time per frame: {average_processing_time:.4f} seconds")
        print(f"Annotated video saved to: {DETECTIONS_VIDEO_PATH}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    main()
