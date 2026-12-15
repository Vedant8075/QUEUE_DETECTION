"""Historical foot, anchor, and overlap rules for the archived comparison."""

from src.config import (
    MIN_TRACK_AGE_SECONDS,
    OVERLAP_LOWER_FRACTION,
    OVERLAP_THRESHOLD,
)
from src.roi.roi_utils import (
    get_anchor_point,
    is_point_in_polygon,
    lower_body_overlap,
)


COUNTING_MODES = ("foot", "anchor", "overlap")
ANCHOR_Y_FRACTION = 0.85


class TrackAgeBook:
    """Track how many processed frames each visible track ID has been seen."""

    def __init__(self):
        self._ages = {}

    def update(self, tracks):
        """Add one observed frame to the age of every track in this frame."""
        for track in tracks:
            track_id = track["track_id"]
            self._ages[track_id] = self._ages.get(track_id, 0) + 1

    def age(self, track_id):
        """Return the number of frames this track ID has been observed."""
        return self._ages.get(track_id, 0)


def count_people_in_rois(
    tracks,
    queue_roi,
    service_roi,
    track_ages,
    min_age_frames,
    counting_mode,
    frame_shape,
):
    """Reproduce the three historical ROI membership rules for comparison."""
    if counting_mode not in COUNTING_MODES:
        raise ValueError(f"Unknown counting mode {counting_mode!r}.")

    queue_count = 0
    service_count = 0
    per_person_results = []

    for track in tracks:
        track_id = track["track_id"]
        x1, y1, x2, y2 = (
            track["x1"],
            track["y1"],
            track["x2"],
            track["y2"],
        )
        age_frames = track_ages.age(track_id)
        anchor_fraction = 1.0 if counting_mode == "foot" else ANCHOR_Y_FRACTION
        anchor_point = get_anchor_point(x1, y1, x2, y2, anchor_fraction)
        queue_overlap = 0.0
        service_overlap = 0.0
        region = "none"
        eligible = age_frames >= min_age_frames

        if eligible and counting_mode == "overlap":
            queue_overlap = lower_body_overlap(
                x1, y1, x2, y2, queue_roi, frame_shape, OVERLAP_LOWER_FRACTION
            )
            service_overlap = lower_body_overlap(
                x1, y1, x2, y2, service_roi, frame_shape, OVERLAP_LOWER_FRACTION
            )
            inside_queue = queue_overlap >= OVERLAP_THRESHOLD
            inside_service = service_overlap >= OVERLAP_THRESHOLD
        elif eligible:
            inside_queue = is_point_in_polygon(anchor_point, queue_roi)
            inside_service = is_point_in_polygon(anchor_point, service_roi)
        else:
            inside_queue = False
            inside_service = False

        if eligible and inside_service:
            region = "service"
            service_count += 1
        elif eligible and inside_queue:
            region = "queue"
            queue_count += 1

        per_person_results.append(
            {
                "track_id": track_id,
                "box": (x1, y1, x2, y2),
                "anchor_point": anchor_point,
                "age_frames": age_frames,
                "eligible": eligible,
                "region": region,
                "queue_overlap": queue_overlap,
                "service_overlap": service_overlap,
            }
        )

    return queue_count, service_count, per_person_results
