# Archived experiments

Experiment outputs and their original scripts are retained here so they do not
mix with current production outputs.

## ByteTrack tuning

All three runs processed 1,452 frames. The saved summaries report:

| Run | Unique IDs | Tracks <1 s | Tracks <3 s | Median track (s) | Average track (s) | Max tracked/frame | Avg processing (s/frame) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 114 | 41 | 59 | 2.86 | 9.24 | 14 | 0.0180 |
| B | 82 | 16 | 26 | 6.91 | 13.77 | 13 | 0.0192 |
| C | 78 | 16 | 25 | 7.10 | 14.50 | 13 | 0.0212 |

Configuration C was selected: compared with B, its saved summary has fewer
unique IDs and a longer median and average track, while the number of short
tracks and maximum people per frame are similar. The selected production
settings remain in `configs/bytetrack_final.yaml`; A/B/C configs, videos,
summaries, and tracking samples are under `tracker_tuning/`.

## Counting-mode comparison

These are the saved results from the 1,452-row
`counting_modes/counting_mode_comparison.csv`. A frame differs when either its
queue or service count differs from foot mode.

| Mode | Average queue | Maximum queue | Average service | Maximum service | Frames differing from foot |
|---|---:|---:|---:|---:|---:|
| Foot | 2.68 | 6 | 1.59 | 3 | 0 |
| Anchor | 3.22 | 6 | 1.60 | 2 | 785 |
| Overlap | 3.33 | 6 | 1.60 | 2 | 888 |

Overlap was selected because it counts the lower half of a tracked box when at
least 0.5 of that region overlaps an ROI, reducing missed counts when feet are
hidden or fall just outside a polygon. Production also requires a track to be
at least 1.0 second old and assigns a person to service if both polygons match.
The comparison script, CSV, and disagreement screenshots are under
`counting_modes/`.

## Detector comparison

No detector-comparison script or saved detector-comparison results were present
when the project was reorganized; no detector metrics are reported.
