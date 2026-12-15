"""Analysis helpers for queue occupancy and visible camera footfall."""

from pathlib import Path

import pandas as pd

from src.config import OBSERVATIONS_PATH


QUEUE_COLUMN = "queue_median"
FOOTFALL_COLUMN = "visible_excl_service_median"
QUEUE_ROLLING_COLUMN = "queue_roll_mean_5s"
FOOTFALL_ROLLING_COLUMN = "visible_excl_service_roll_mean_5s"

QUEUE_OVER_TIME_TITLE = "Queue length over time (people in the queue area)"
FOOTFALL_OVER_TIME_TITLE = (
    "Visible footfall over time (people in camera view, "
    "excluding the service area)"
)
QUEUE_VS_FOOTFALL_TITLE = "Queue length and visible footfall over time"
QUEUE_DISTRIBUTION_TITLE = (
    "Distribution of queue length (seconds per count)"
)
FOOTFALL_DISTRIBUTION_TITLE = (
    "Distribution of visible footfall (seconds per count)"
)
QUEUE_AXIS_LABEL = "People in queue area"
FOOTFALL_AXIS_LABEL = "People visible (excluding service area)"


def load_observations(path=OBSERVATIONS_PATH):
    """Load second-level observations and verify columns required for analysis."""
    observations_path = Path(path)
    observations = pd.read_csv(observations_path)
    required_columns = {
        "second",
        QUEUE_COLUMN,
        FOOTFALL_COLUMN,
        QUEUE_ROLLING_COLUMN,
        FOOTFALL_ROLLING_COLUMN,
    }
    missing_columns = required_columns.difference(observations.columns)
    if missing_columns:
        raise ValueError(
            f"{observations_path} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    if observations.empty:
        raise ValueError(f"No observations found in {observations_path}.")
    required_values = ["second", QUEUE_COLUMN, FOOTFALL_COLUMN]
    if observations[required_values].isna().any().any():
        raise ValueError(
            f"{observations_path} contains missing values in per-second "
            "queue/footfall observations."
        )
    return observations.sort_values("second").reset_index(drop=True)


def summary_statistics(values):
    """Return descriptive statistics, including the share of seconds at zero."""
    values = pd.Series(values).dropna()
    if values.empty:
        raise ValueError("Cannot summarize an empty series.")
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "percent_seconds_at_zero": float(values.eq(0).mean() * 100),
    }


def find_peak_periods(
    observations,
    value_column,
    rolling_column=None,
    percentile=90,
    min_duration_seconds=3,
):
    """Find contiguous periods above a percentile of the trailing 5-second mean."""
    if rolling_column is None:
        rolling_column = f"{value_column}_roll_mean_5s"
        if rolling_column not in observations:
            rolling_column = None

    values = observations[value_column]
    rolling_values = (
        observations[rolling_column]
        if rolling_column
        else values.rolling(window=5, min_periods=5).mean()
    )
    eligible = rolling_values.dropna()
    if eligible.empty:
        return pd.DataFrame(
            columns=[
                "start_second",
                "end_second",
                "duration_seconds",
                "peak_value",
                "mean_value",
            ]
        )

    threshold = float(eligible.quantile(percentile / 100))
    peak_rows = observations.loc[rolling_values >= threshold, ["second"]].copy()
    peak_rows["rolling_value"] = rolling_values[rolling_values >= threshold]
    peak_rows["group"] = peak_rows["second"].diff().ne(1).cumsum()

    periods = []
    for _, period in peak_rows.groupby("group", sort=True):
        duration_seconds = int(len(period))
        if duration_seconds < min_duration_seconds:
            continue
        periods.append(
            {
                "start_second": int(period["second"].iloc[0]),
                "end_second": int(period["second"].iloc[-1]),
                "duration_seconds": duration_seconds,
                "peak_value": float(period["rolling_value"].max()),
                "mean_value": float(period["rolling_value"].mean()),
            }
        )
    return pd.DataFrame(
        periods,
        columns=[
            "start_second",
            "end_second",
            "duration_seconds",
            "peak_value",
            "mean_value",
        ],
    )


def occupancy_distribution(values):
    """Return one row per observed per-second occupancy value and its duration."""
    values = pd.Series(values).dropna()
    distribution = values.value_counts().sort_index()
    return pd.DataFrame(
        {
            "count_value": distribution.index.astype(float),
            "seconds": distribution.to_numpy(dtype=int),
        }
    )
