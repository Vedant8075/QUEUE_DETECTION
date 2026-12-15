"""Create descriptive queue and visible-camera-footfall analyses."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from textwrap import fill

from src.analytics.analysis import (
    FOOTFALL_AXIS_LABEL,
    FOOTFALL_COLUMN,
    FOOTFALL_DISTRIBUTION_TITLE,
    FOOTFALL_OVER_TIME_TITLE,
    FOOTFALL_ROLLING_COLUMN,
    QUEUE_AXIS_LABEL,
    QUEUE_COLUMN,
    QUEUE_DISTRIBUTION_TITLE,
    QUEUE_OVER_TIME_TITLE,
    QUEUE_ROLLING_COLUMN,
    QUEUE_VS_FOOTFALL_TITLE,
    find_peak_periods,
    load_observations,
    occupancy_distribution,
    summary_statistics,
)
from src.config import ANALYSIS_OUTPUT_DIRECTORY


def save_summary(path, metric_name, values):
    """Write one row containing the requested descriptive statistics."""
    statistics = summary_statistics(values)
    pd.DataFrame([{"metric": metric_name, **statistics}]).to_csv(path, index=False)
    return statistics


def save_distribution_plot(path, title, values):
    distribution = occupancy_distribution(values)
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(
        distribution["count_value"],
        distribution["seconds"],
        width=0.8,
        color="#4c78a8",
        label="Seconds at this count",
    )
    axis.set_title(fill(title, width=92), fontsize=9)
    axis.set_xlabel("Count (people)")
    axis.set_ylabel("Seconds")
    axis.set_xticks(distribution["count_value"])
    axis.legend()
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_time_plot(
    path,
    title,
    observations,
    value_column,
    rolling_column,
    metric_label,
    peak_periods,
):
    figure, axis = plt.subplots(figsize=(12, 5))
    seconds = observations["second"]
    axis.plot(
        seconds,
        observations[value_column],
        color="#4c78a8",
        linewidth=1,
        alpha=0.8,
        label="Per-second median",
    )
    axis.plot(
        seconds,
        observations[rolling_column],
        color="#e45756",
        linewidth=2.5,
        label="5 s rolling mean",
    )
    for index, period in peak_periods.iterrows():
        axis.axvspan(
            period["start_second"] - 0.5,
            period["end_second"] + 0.5,
            color="#f2cf5b",
            alpha=0.25,
            label="Peak period (top 10%)" if index == 0 else None,
        )
    axis.set_title(fill(title, width=100), fontsize=9)
    axis.set_xlabel("Video time (s)")
    axis.set_ylabel(metric_label)
    axis.set_xlim(float(seconds.min()) - 0.5, float(seconds.max()) + 0.5)
    axis.legend()
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def busiest_ten_second_window(observations, value_column):
    """Return the earliest 10-second window with the greatest mean occupancy."""
    rolling_mean = observations[value_column].rolling(
        window=10, min_periods=10
    ).mean()
    if rolling_mean.dropna().empty:
        raise ValueError("At least 10 observations are required for a 10-second window.")
    end_index = rolling_mean.idxmax()
    end_second = int(observations.loc[end_index, "second"])
    return end_second - 9, float(rolling_mean.loc[end_index])


def analyze_series(observations, label, value_column, rolling_column, definition):
    """Save both analysis plots/CSVs and print the series results."""
    is_queue = label == "queue"
    metric_label = QUEUE_AXIS_LABEL if is_queue else FOOTFALL_AXIS_LABEL
    summary_name = "queue_count" if is_queue else "visible_excl_service"
    distribution_title = (
        QUEUE_DISTRIBUTION_TITLE if is_queue else FOOTFALL_DISTRIBUTION_TITLE
    )
    peaks = find_peak_periods(
        observations,
        value_column,
        rolling_column=rolling_column,
        percentile=90,
        min_duration_seconds=3,
    )
    summary = save_summary(
        ANALYSIS_OUTPUT_DIRECTORY / f"{label}_summary.csv",
        summary_name,
        observations[value_column],
    )
    peaks.to_csv(ANALYSIS_OUTPUT_DIRECTORY / f"{label}_peaks.csv", index=False)

    save_time_plot(
        ANALYSIS_OUTPUT_DIRECTORY / f"{label}_over_time.png",
        definition,
        observations,
        value_column,
        rolling_column,
        metric_label,
        peaks,
    )
    save_distribution_plot(
        ANALYSIS_OUTPUT_DIRECTORY / f"{label}_distribution.png",
        distribution_title,
        observations[value_column],
    )

    start_second, window_mean = busiest_ten_second_window(
        observations, value_column
    )
    print(f"\n{label.upper()} summary statistics ({summary_name}):")
    for name, value in summary.items():
        print(f"  {name}: {value:.4f}")
    print(f"{label.upper()} peak periods (90th percentile, at least 3 s):")
    if peaks.empty:
        print("  None")
    else:
        print(peaks.to_string(index=False))
    print(
        f"Busiest 10-second {label} window: starts at second "
        f"{start_second}, mean={window_mean:.4f}"
    )
    correlation = observations[QUEUE_COLUMN].corr(observations[FOOTFALL_COLUMN])
    print(f"Queue/footfall Pearson correlation: {correlation:.4f}")
    return peaks


def save_comparison_plot(observations):
    """Plot queue and visible-camera-footfall across the full observation period."""
    queue_values = observations[QUEUE_COLUMN]
    footfall_values = observations[FOOTFALL_COLUMN]
    queue_scale = max(float(queue_values.max()), 1.0)
    footfall_scale = max(float(footfall_values.max()), 1.0)
    use_second_axis = max(queue_scale, footfall_scale) / min(
        queue_scale, footfall_scale
    ) > 1.5

    figure, axis = plt.subplots(figsize=(12, 5))
    queue_line = axis.plot(
        observations["second"],
        queue_values,
        color="#4c78a8",
        linewidth=1.8,
        label="Queue length",
    )[0]
    axis.set_xlabel("Video time (s)")
    axis.set_ylabel(QUEUE_AXIS_LABEL)
    axis.set_xlim(
        float(observations["second"].min()) - 0.5,
        float(observations["second"].max()) + 0.5,
    )

    if use_second_axis:
        footfall_axis = axis.twinx()
        footfall_line = footfall_axis.plot(
            observations["second"],
            footfall_values,
            color="#e45756",
            linewidth=1.8,
            label="Visible footfall",
        )[0]
        footfall_axis.set_ylabel(FOOTFALL_AXIS_LABEL)
        lines = [queue_line, footfall_line]
    else:
        footfall_line = axis.plot(
            observations["second"],
            footfall_values,
            color="#e45756",
            linewidth=1.8,
            label="Visible footfall",
        )[0]
        axis.set_ylabel(FOOTFALL_AXIS_LABEL)
        lines = [queue_line, footfall_line]

    axis.set_title(QUEUE_VS_FOOTFALL_TITLE)
    axis.set_xlim(
        float(observations["second"].min()) - 0.5,
        float(observations["second"].max()) + 0.5,
    )
    if use_second_axis:
        footfall_axis.set_xlim(
            float(observations["second"].min()) - 0.5,
            float(observations["second"].max()) + 0.5,
        )
    axis.legend(lines, [line.get_label() for line in lines], loc="upper left")
    figure.tight_layout(rect=(0, 0, 1, 0.72))
    path = ANALYSIS_OUTPUT_DIRECTORY / "queue_vs_footfall.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    ANALYSIS_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    observations = load_observations()
    print(
        f"Analyzing {len(observations)} seconds "
        f"({observations['second'].min()}-{observations['second'].max()})."
    )

    analyze_series(
        observations,
        "queue",
        QUEUE_COLUMN,
        QUEUE_ROLLING_COLUMN,
        QUEUE_OVER_TIME_TITLE,
    )
    analyze_series(
        observations,
        "footfall",
        FOOTFALL_COLUMN,
        FOOTFALL_ROLLING_COLUMN,
        FOOTFALL_OVER_TIME_TITLE,
    )
    save_comparison_plot(observations)

    print("\nAnalysis files saved:")
    for filename in (
        "queue_over_time.png",
        "queue_distribution.png",
        "queue_summary.csv",
        "queue_peaks.csv",
        "footfall_over_time.png",
        "footfall_distribution.png",
        "footfall_summary.csv",
        "footfall_peaks.csv",
        "queue_vs_footfall.png",
    ):
        print(f"  {ANALYSIS_OUTPUT_DIRECTORY / filename}")


if __name__ == "__main__":
    main()
