from ultralytics import YOLO

from src.config import DETECTOR_CONF, MODEL_PATH


class PersonDetector:
    """Detect people in video frames using an Ultralytics YOLO model."""

    def __init__(self, model_path=MODEL_PATH, confidence_threshold=DETECTOR_CONF):
        """Load the YOLO model once and store the detection settings."""
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold

    def detect(self, frame):
        """Return person detections with integer pixel coordinates.

        COCO class ID 0 represents a person. Each box uses the (x1, y1, x2,
        y2) format: top-left and bottom-right corners in frame pixel space.
        """
        results = self.model(
            frame,
            classes=[0],
            conf=self.confidence_threshold,
            verbose=False,
        )
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(
                    {
                        "x1": int(x1),
                        "y1": int(y1),
                        "x2": int(x2),
                        "y2": int(y2),
                        "confidence": float(box.conf[0].item()),
                        "class_id": int(box.cls[0].item()),
                    }
                )
        return detections
