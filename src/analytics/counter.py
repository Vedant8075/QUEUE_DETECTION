from src.config import (
    MIN_TRACK_AGE_SECONDS,
    OVERLAP_LOWER_FRACTION,
    OVERLAP_THRESHOLD,
)
from src.roi.roi_utils import get_anchor_point, lower_body_overlap


# visible_excl_service counts eligible tracks in the camera view except those
# assigned to the service ROI.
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
    frame_shape,
):
    """Count eligible visible tracks whose lower bodies overlap either ROI.

    Counts are per person in this frame, not unique IDs across the video. A
    person inside both polygons is assigned to the service ROI only.
    """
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
        anchor_point = get_anchor_point(x1, y1, x2, y2, 0.85)
        queue_overlap = 0.0
        service_overlap = 0.0
        region = "none"
        eligible = age_frames >= min_age_frames

        if eligible:
            queue_overlap = lower_body_overlap(
                x1,
                y1,
                x2,
                y2,
                queue_roi,
                frame_shape,
                OVERLAP_LOWER_FRACTION,
            )
            service_overlap = lower_body_overlap(
                x1,
                y1,
                x2,
                y2,
                service_roi,
                frame_shape,
                OVERLAP_LOWER_FRACTION,
            )
            inside_queue = queue_overlap >= OVERLAP_THRESHOLD
            inside_service = service_overlap >= OVERLAP_THRESHOLD
        else:
            inside_queue = False
            inside_service = False

        # Service takes priority when the lower body overlaps both ROIs.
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

    visible_excl_service = sum(
        person["eligible"] and person["region"] != "service"
        for person in per_person_results
    )
    return queue_count, service_count, visible_excl_service, per_person_results
