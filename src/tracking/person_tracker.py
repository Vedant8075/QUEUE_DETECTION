from ultralytics import YOLO

from src.config import DETECTOR_CONF, MODEL_PATH, TRACKER_CONFIG_PATH


class PersonTracker:
    """Track people in successive frames using Ultralytics ByteTrack."""

    def __init__(
        self,
        model_path=MODEL_PATH,
        confidence_threshold=DETECTOR_CONF,
        tracker_config=TRACKER_CONFIG_PATH,
    ):
        """Load the YOLO model once and save the tracking settings."""
        self.model = YOLO(str(model_path))
        self.confidence_threshold = confidence_threshold
        self.tracker_config = tracker_config

    def track(self, frame):
        """Return tracked person boxes and their assigned tracking IDs.

        ByteTrack IDs are assigned by this model.track() call. persist=True
        keeps the tracker's memory between consecutive frames. ByteTrack uses
        predicted positions from a Kalman filter and box overlap (IoU) to match
        detections with existing tracks. It also considers lower-confidence
        detections during association, helping keep a track alive when a person's
        detection becomes weak or partially obscured.
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker=str(self.tracker_config),
            classes=[0],
            conf=self.confidence_threshold,
            verbose=False,
        )

        if not results or results[0].boxes.id is None:
            return []

        boxes = results[0].boxes
        track_ids = boxes.id.int().tolist()
        coordinates = boxes.xyxy.int().tolist()
        confidences = boxes.conf.tolist()

        return [
            {
                "track_id": int(track_id),
                "x1": int(box[0]),
                "y1": int(box[1]),
                "x2": int(box[2]),
                "y2": int(box[3]),
                "confidence": float(confidence),
            }
            for track_id, box, confidence in zip(
                track_ids, coordinates, confidences
            )
        ]
