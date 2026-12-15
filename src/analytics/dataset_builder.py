from pathlib import Path

import pandas as pd

from src.config import FRAME_COUNTS_PATH, OBSERVATIONS_PATH


COUNT_COLUMNS = (
    "queue_median",
    "queue_mean",
    "queue_max",
    "service_median",
    "service_mean",
    "service_max",
    "visible_excl_service_median",
    "visible_excl_service_mean",
    "visible_excl_service_max",
)


def build_dataset(
    frame_counts_path=FRAME_COUNTS_PATH,
    output_path=OBSERVATIONS_PATH,
):
    """Aggregate frame counts into second-level observations and past-only features."""
    frame_counts_path = Path(frame_counts_path)
    output_path = Path(output_path)
    frame_counts = pd.read_csv(frame_counts_path)

    required_columns = {
        "frame_index",
        "video_time_ms",
        "queue_count",
        "service_count",
        "visible_excl_service",
        "total_tracked",
    }
    missing_columns = required_columns.difference(frame_counts.columns)
    if missing_columns:
        raise ValueError(
            f"{frame_counts_path} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    if frame_counts.empty:
        raise ValueError(f"No frame-count rows found in {frame_counts_path}.")

    frame_counts["second"] = (frame_counts["video_time_ms"] // 1000).astype("int64")
    grouped = (
        frame_counts.groupby("second", sort=True)
        .agg(
            queue_median=("queue_count", "median"),
            queue_mean=("queue_count", "mean"),
            queue_max=("queue_count", "max"),
            service_median=("service_count", "median"),
            service_mean=("service_count", "mean"),
            service_max=("service_count", "max"),
            visible_excl_service_median=("visible_excl_service", "median"),
            visible_excl_service_mean=("visible_excl_service", "mean"),
            visible_excl_service_max=("visible_excl_service", "max"),
            frames_in_second=("frame_index", "count"),
            total_tracked_mean=("total_tracked", "mean"),
        )
        .sort_index()
    )

    first_second = int(grouped.index.min())
    last_second = int(grouped.index.max())
    print(
        f"Dropping first second ({first_second}) because tracks are still "
        "too young to count."
    )
    grouped = grouped.drop(index=first_second)
    expected_seconds = pd.RangeIndex(
        start=first_second + 1,
        stop=last_second + 1,
        name="second",
    )
    missing_seconds = expected_seconds.difference(grouped.index)
    if len(missing_seconds):
        print(
            f"Missing seconds in sequence ({len(missing_seconds)}): "
            f"{missing_seconds.tolist()}"
        )
    else:
        print("Missing seconds in sequence: none")

    observations = grouped.reindex(expected_seconds)
    observations.index.name = "second"

    # Full windows ensure each rolling statistic uses exactly the named past/current seconds.
    observations["queue_roll_mean_5s"] = observations["queue_median"].rolling(
        window=5, min_periods=5
    ).mean()
    observations["queue_roll_mean_10s"] = observations["queue_median"].rolling(
        window=10, min_periods=10
    ).mean()
    observations["service_roll_mean_5s"] = observations["service_median"].rolling(
        window=5, min_periods=5
    ).mean()
    observations["service_roll_mean_10s"] = observations["service_median"].rolling(
        window=10, min_periods=10
    ).mean()
    observations["visible_excl_service_roll_mean_5s"] = observations[
        "visible_excl_service_median"
    ].rolling(window=5, min_periods=5).mean()
    observations["visible_excl_service_roll_mean_10s"] = observations[
        "visible_excl_service_median"
    ].rolling(window=10, min_periods=10).mean()
    observations["queue_growth_5s"] = observations["queue_median"] - observations[
        "queue_median"
    ].shift(5)
    observations["queue_lag_1s"] = observations["queue_median"].shift(1)
    observations["queue_lag_5s"] = observations["queue_median"].shift(5)
    observations["service_lag_1s"] = observations["service_median"].shift(1)
    observations["service_lag_5s"] = observations["service_median"].shift(5)
    observations["visible_excl_service_growth_5s"] = observations[
        "visible_excl_service_median"
    ] - observations["visible_excl_service_median"].shift(5)
    observations["visible_excl_service_lag_1s"] = observations[
        "visible_excl_service_median"
    ].shift(1)
    observations["visible_excl_service_lag_5s"] = observations[
        "visible_excl_service_median"
    ].shift(5)

    observations = observations.reset_index()
    missing_value_rows = int(observations.isna().any(axis=1).sum())
    print(f"Rows with one or more missing values: {missing_value_rows}")
    print(f"Number of rows: {len(observations)}")
    print(f"Missing seconds in the output sequence: {len(missing_seconds)}")

    print("Count-column minimum and maximum:")
    for column in COUNT_COLUMNS:
        print(
            f"  {column}: min={observations[column].min()}, "
            f"max={observations[column].max()}"
        )

    negative_values = {}
    for column in COUNT_COLUMNS:
        values = observations[column].dropna()
        negative_values[column] = int((values < 0).sum())
    negative_count = sum(negative_values.values())
    if negative_count:
        print(f"Negative count values found: {negative_values}")
    else:
        print("Negative count values: none")

    frames_min = observations["frames_in_second"].min()
    frames_max = observations["frames_in_second"].max()
    print(f"frames_in_second: min={frames_min}, max={frames_max}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations.to_csv(output_path, index=False, na_rep="")
    print(f"Saved dataset to: {output_path.resolve()}")
    print("First 10 rows:")
    print(observations.head(10).to_string(index=False))
    return observations
