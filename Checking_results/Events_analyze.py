
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = Path(
    r"D:\Desktop\Computational Social Science\Project\Week_1\data\reddit_ukraine_support_processed.csv"
)

OUTPUT_DIR = Path("event_analysis_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATE_COLUMN = "date"

WINDOW = 5
BASELINE_DAYS = 90

EVENTS = {
    "Kharkiv counteroffensive": "2022-09-09",
    "Russian mobilisation": "2022-09-21",
    "Kherson liberation": "2022-11-11",
}


# ============================================================
# 2. LOAD DATA AND CALCULATE DAILY VOLUME
# ============================================================

def load_daily_volume(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    print("Loading dataset in chunks...")

    # Initialize counters for every day of 2022
    daily = pd.Series(
        0,
        index=pd.date_range("2022-01-01", "2022-12-31", freq="D"),
        dtype="int64"
    )

    chunksize = 200_000
    total_rows = 0
    processed_rows = 0

    for chunk in pd.read_csv(
        path,
        usecols=[DATE_COLUMN],
        chunksize=chunksize,
        low_memory=True
    ):
        total_rows += len(chunk)

        dates = pd.to_datetime(
            chunk[DATE_COLUMN],
            errors="coerce"
        )

        # Keep only valid dates from 2022
        dates = dates[
            dates.notna() &
            (dates.dt.year == 2022)
        ].dt.normalize()

        # Count records per day in this chunk
        counts = dates.value_counts()

        # Add chunk counts to the global daily counter
        daily = daily.add(counts, fill_value=0)

        processed_rows += len(chunk)

        print(
            f"Processed {processed_rows:,} rows...",
            end="\r"
        )

    daily = daily.fillna(0).astype("int64")

    print("\nLoading completed.")
    print(f"Total rows processed: {total_rows:,}")
    print(f"Records from 2022: {daily.sum():,}")
    print(f"Daily observations: {len(daily)}")

    return daily.astype(float)


# ============================================================
# 3. CALCULATE PRE/POST CHANGE
# ============================================================

def calculate_change(series, center, window=WINDOW):

    before = series.loc[
        center - pd.Timedelta(days=window):
        center - pd.Timedelta(days=1)
    ]

    after = series.loc[
        center + pd.Timedelta(days=1):
        center + pd.Timedelta(days=window)
    ]

    if len(before) != window or len(after) != window:
        return None

    mean_before = before.mean()
    mean_after = after.mean()

    if mean_before == 0:
        return None

    change_pct = (
        (mean_after - mean_before) / mean_before * 100
    )

    return {
        "mean_before": mean_before,
        "mean_after": mean_after,
        "change_pct": change_pct,
    }


# ============================================================
# 4. FIND ELIGIBLE PLACEBO DATES
# ============================================================

event_dates = {
    name: pd.Timestamp(date)
    for name, date in EVENTS.items()
}


def get_placebo_dates(event_date, series):

    baseline_start = (
        event_date - pd.Timedelta(days=BASELINE_DAYS)
    )

    baseline_end = event_date - pd.Timedelta(days=1)

    first_candidate = (
        baseline_start + pd.Timedelta(days=WINDOW)
    )

    last_candidate = (
        baseline_end - pd.Timedelta(days=WINDOW)
    )

    candidates = pd.date_range(
        first_candidate,
        last_candidate,
        freq="D"
    )

    eligible = []

    for candidate in candidates:

        # Exclude placebo windows overlapping
        # any real event window (+/- WINDOW days).
        overlaps_event = any(
            abs((candidate - real_date).days) <= 2 * WINDOW
            for real_date in event_dates.values()
        )

        if overlaps_event:
            continue

        result = calculate_change(series, candidate)

        if result is not None:
            eligible.append(candidate)

    return eligible


# ============================================================
# ROBUSTNESS CHECK: NON-OVERLAPPING PLACEBO WINDOWS
# ============================================================

def build_nonoverlap_schedules(candidates, min_gap=2 * WINDOW + 1):
    """
    Build alternative placebo-date schedules.

    Within each schedule, placebo dates are at least 11 days apart,
    so their +/- 5-day windows do not overlap.

    Different schedules may overlap with each other.
    They must NOT be pooled as independent observations.
    """

    candidates = sorted(candidates)
    schedules = []
    seen = set()

    # Try different starting offsets to reduce dependence
    # on an arbitrary first selected date.
    for offset in range(min_gap):

        selected = []

        for candidate in candidates[offset:]:

            if not selected:
                selected.append(candidate)

            elif (candidate - selected[-1]).days >= min_gap:
                selected.append(candidate)

        schedule_key = tuple(selected)

        if len(selected) >= 2 and schedule_key not in seen:
            schedules.append(selected)
            seen.add(schedule_key)

    return schedules


def run_nonoverlap_check(daily):

    rows = []

    for event_name, event_date in event_dates.items():

        print(f"\nAnalyzing: {event_name}")

        real = calculate_change(daily, event_date)

        if real is None:
            print("WARNING: Cannot calculate real event effect.")
            continue

        real_change = real["change_pct"]

        # Get the same eligible candidates as in the first analysis
        candidates = get_placebo_dates(event_date, daily)

        # Build alternative non-overlapping schedules
        schedules = build_nonoverlap_schedules(candidates)

        print(f"Eligible candidate dates: {len(candidates)}")
        print(f"Non-overlapping schedules: {len(schedules)}")

        event_p_values = []

        for schedule_number, schedule in enumerate(schedules, start=1):

            placebo_changes = []

            for placebo_date in schedule:

                result = calculate_change(daily, placebo_date)

                if result is not None:
                    placebo_changes.append(result["change_pct"])

            placebo_changes = np.array(
                placebo_changes,
                dtype=float
            )

            n = len(placebo_changes)

            if n == 0:
                continue

            # Empirical p-values for this schedule
            p_two_sided = (
                1 + np.sum(
                    np.abs(placebo_changes) >= abs(real_change)
                )
            ) / (n + 1)

            p_increase = (
                1 + np.sum(placebo_changes >= real_change)
            ) / (n + 1)

            event_p_values.append(p_two_sided)

            rows.append({
                "Event": event_name,
                "Schedule": schedule_number,
                "Placebo dates": n,
                "Real change (%)": real_change,
                "Placebo median (%)": np.median(placebo_changes),
                "Placebo 95th percentile (%)": np.percentile(
                    placebo_changes, 95
                ),
                "Two-sided p-value": p_two_sided,
                "Upper-tail p-value": p_increase,
            })

        if event_p_values:
            print(
                f"Two-sided p-value range: "
                f"{min(event_p_values):.3f} - "
                f"{max(event_p_values):.3f}"
            )

    return pd.DataFrame(rows)


# ============================================================
# MAIN: RUN THE ROBUSTNESS CHECK
# ============================================================



# ============================================================
# 5. RUN PLACEBO TEST
# ============================================================

def run_analysis(daily):

    results = []
    placebo_results = {}

    for event_name, event_date in event_dates.items():

        print(f"\nAnalyzing: {event_name}")

        real = calculate_change(daily, event_date)

        if real is None:
            print("WARNING: Cannot calculate real event effect.")
            continue

        placebo_dates = get_placebo_dates(event_date, daily)

        placebo_changes = []

        for placebo_date in placebo_dates:

            result = calculate_change(daily, placebo_date)

            if result is not None:
                placebo_changes.append(result["change_pct"])

        placebo_changes = np.array(
            placebo_changes,
            dtype=float
        )

        placebo_results[event_name] = placebo_changes

        if len(placebo_changes) == 0:
            print("WARNING: No eligible placebo dates.")
            continue

        real_change = real["change_pct"]

        # Two-sided empirical p-value
        p_two_sided = (
            1 + np.sum(
                np.abs(placebo_changes) >= abs(real_change)
            )
        ) / (len(placebo_changes) + 1)

        # Upper-tail empirical p-value
        p_increase = (
            1 + np.sum(placebo_changes >= real_change)
        ) / (len(placebo_changes) + 1)

        results.append({
            "Event": event_name,
            "Date": event_date.date(),
            "Mean before": real["mean_before"],
            "Mean after": real["mean_after"],
            "Real change (%)": real_change,
            "Placebo dates": len(placebo_changes),
            "Placebo median (%)": np.median(placebo_changes),
            "Placebo 95th percentile (%)": np.percentile(
                placebo_changes, 95
            ),
            "Two-sided p-value": p_two_sided,
            "Upper-tail p-value": p_increase,
        })

        print(f"Real change: {real_change:.2f}%")
        print(f"Eligible placebo dates: {len(placebo_changes)}")

    return pd.DataFrame(results), placebo_results


# ============================================================
# 6. SAVE RESULTS
# ============================================================

def save_results(results, placebo_results):

    if results.empty:
        print("No results to save.")
        return

    csv_path = OUTPUT_DIR / "event_results.csv"

    results.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nResults saved to: {csv_path}")

    # Save placebo distributions
    placebo_data = []

    for event_name, values in placebo_results.items():

        for value in values:
            placebo_data.append({
                "Event": event_name,
                "Change (%)": value
            })

    placebo_df = pd.DataFrame(placebo_data)

    placebo_path = OUTPUT_DIR / "placebo_distributions.csv"

    placebo_df.to_csv(
        placebo_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Placebo data saved to: {placebo_path}")


# ============================================================
# 7. VISUALIZE PLACEBO DISTRIBUTIONS
# ============================================================

def plot_results(results, placebo_results):

    if results.empty:
        return

    fig, axes = plt.subplots(
        1,
        len(placebo_results),
        figsize=(16, 5),
        squeeze=False
    )

    for ax, (event_name, placebo_changes) in zip(
        axes[0],
        placebo_results.items()
    ):

        if len(placebo_changes) == 0:
            continue

        row = results.loc[
            results["Event"] == event_name
        ]

        if row.empty:
            continue

        real_change = row["Real change (%)"].iloc[0]

        ax.hist(
            placebo_changes,
            bins=15,
            color="skyblue",
            edgecolor="white",
            alpha=0.9
        )

        ax.axvline(
            real_change,
            color="blue",
            linewidth=2,
            linestyle="--",
            label=f"Real event: {real_change:.1f}%"
        )

        ax.axvline(
            np.median(placebo_changes),
            color="gray",
            linewidth=1.5,
            linestyle=":",
            label="Placebo median"
        )

        ax.set_title(event_name)
        ax.set_xlabel("Change in daily volume (%)")
        ax.set_ylabel("Number of placebo dates")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Real event effects compared with placebo dates",
        fontsize=13
    )

    plt.tight_layout()

    plot_path = OUTPUT_DIR / "placebo_distributions.png"

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight"
    )

    print(f"Plot saved to: {plot_path}")

    plt.show()


# ============================================================
# 8. MAIN
# ============================================================

def main():

    daily = load_daily_volume(DATASET_PATH)

    results = run_nonoverlap_check(daily)

    if results.empty:
        print("No valid results were generated.")
        return

    print("\n" + "=" * 90)
    print("NON-OVERLAPPING PLACEBO CHECK")
    print("=" * 90)

    print(results.round(3).to_string(index=False))

    output_path = OUTPUT_DIR / "nonoverlap_check.csv"

    results.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nResults saved to: {output_path}")

    # Summary: p-value range for each event
    summary = (
        results.groupby("Event")
        .agg(
            Schedules=("Schedule", "count"),
            Min_p=("Two-sided p-value", "min"),
            Median_p=("Two-sided p-value", "median"),
            Max_p=("Two-sided p-value", "max"),
            Min_placebo_dates=("Placebo dates", "min"),
            Max_placebo_dates=("Placebo dates", "max"),
        )
        .reset_index()
    )

    print("\nSUMMARY BY EVENT\n")
    print(summary.round(3).to_string(index=False))

    summary_path = OUTPUT_DIR / "nonoverlap_summary.csv"

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()

