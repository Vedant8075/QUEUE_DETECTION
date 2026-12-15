import cv2

from src.config import FIRST_FRAME_PATH, VIDEO_PATH
from src.video_io import get_video_properties, open_video, read_first_frame


def main():
    capture = open_video(VIDEO_PATH)
    try:
        properties = get_video_properties(capture)
        frame = read_first_frame(capture)
        duration_minutes = int(properties["duration_seconds"] // 60)
        duration_seconds = properties["duration_seconds"] % 60

        print(f"FPS: {properties['fps']}")
        print(
            f"Resolution: {properties['width']} x {properties['height']}"
        )
        print(f"Total frames: {properties['frame_count']}")
        print(
            f"Duration: {duration_minutes} minutes "
            f"{duration_seconds:.2f} seconds"
        )
        print(f"First frame shape: {frame.shape}")
        print(f"First frame dtype: {frame.dtype}")

        output_path = FIRST_FRAME_PATH
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), frame):
            raise RuntimeError(f"Could not save first frame to {output_path.resolve()}")
        print(f"First frame saved to: {output_path}")

        try:
            cv2.imshow("First video frame", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error as error:
            print(f"Display unavailable; saved frame remains at {output_path}: {error}")
    finally:
        capture.release()


if __name__ == "__main__":
    main()
