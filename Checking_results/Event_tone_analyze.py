
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    r"D:\Desktop\Computational Social Science\Project\Week_1\data"
    r"\reddit_ukraine_support_processed.csv"
)

OUTPUT_DIR = Path(
    r"D:\Desktop\Computational Social Science\Project\Week_1\results\tone"
)

CHUNK_SIZE = 100_000

COUNTRIES = ["Ukraine", "Russia"]

EVENTS = {
    "Kharkiv counteroffensive": pd.Timestamp("2022-09-09"),
    "Russian mobilisation": pd.Timestamp("2022-09-21"),
    "Kherson liberation": pd.Timestamp("2022-11-11"),
}

WINDOW = 5
PLACEBO_LOOKBACK = 90

# Minimum number of days with available tone values
# required on each side of an event.
MIN_VALID_DAYS = 4

# Number of alternative non-overlapping placebo schedules.
N_SCHEDULES = 11

YEAR_START = pd.Timestamp("2022-01-01")
YEAR_END = pd.Timestamp("2022-12-31")


# ============================================================
# 1. LOAD AND AGGREGATE DAILY TONE
# ============================================================

def load_daily_tone():
    """
    Reads the CSV in chunks and calculates daily weighted
    positive, negative and total sentiment weights.

    Each reaction JSON contains country: sentiment pairs.

    Weight of each record:
        w = 1 / sqrt(thread_n)

    Daily net tone:
        (weighted_positive - weighted_negative)
        / weighted_total
    """

    print("Reading dataset and calculating daily tone...")

    # key: (date, country)
    # value: [total_weight, positive_weight,
    #         negative_weight, number_of_pairs]
    totals = defaultdict(lambda: [0.0, 0.0, 0.0, 0])

    malformed_json = 0
    invalid_rows = 0
    processed_rows = 0

    reader = pd.read_csv(
        INPUT_FILE,
        usecols=["date", "reaction", "thread_n"],
        chunksize=CHUNK_SIZE,
        low_memory=True
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        chunk["date"] = pd.to_datetime(
            chunk["date"], errors="coerce"
        )

        # Only 2022 is relevant.
        chunk = chunk[
            (chunk["date"] >= YEAR_START)
            & (chunk["date"] <= YEAR_END)
        ]

        for date, reaction, thread_n in chunk[
            ["date", "reaction", "thread_n"]
        ].itertuples(index=False, name=None):

            if pd.isna(date) or pd.isna(reaction):
                invalid_rows += 1
                continue

            try:
                thread_n = float(thread_n)

                if not math.isfinite(thread_n) or thread_n <= 0:
                    invalid_rows += 1
                    continue

                reactions = json.loads(reaction)

                if not isinstance(reactions, dict):
                    invalid_rows += 1
                    continue

            except (ValueError, TypeError, json.JSONDecodeError):
                malformed_json += 1
                continue

            weight = 1.0 / math.sqrt(thread_n)

            for country in COUNTRIES:

                if country not in reactions:
                    continue

                try:
                    sentiment = int(reactions[country])
                except (ValueError, TypeError):
                    invalid_rows += 1
                    continue

                if sentiment not in (-1, 0, 1):
                    invalid_rows += 1
                    continue

                key = (date.normalize(), country)
                values = totals[key]

                values[0] += weight

                if sentiment == 1:
                    values[1] += weight
                elif sentiment == -1:
                    values[2] += weight

                values[3] += 1

            processed_rows += 1

        print(
            f"Chunk {chunk_number}: "
            f"{processed_rows:,} relevant rows processed"
        )

    records = []

    for (date, country), values in totals.items():

        total_weight, positive_weight, negative_weight, n_pairs = values

        net_tone = (
            positive_weight - negative_weight
        ) / total_weight

        records.append({
            "date": date,
            "country": country,
            "net_tone": net_tone,
            "n_pairs": n_pairs,
            "total_weight": total_weight,
            "positive_weight": positive_weight,
            "negative_weight": negative_weight,
        })

    daily = pd.DataFrame(records)

    if daily.empty:
        raise ValueError(
            "No daily tone observations found for 2022."
        )

    daily = daily.sort_values(["country", "date"])

    print("\nData loading completed.")
    print(f"Malformed JSON rows: {malformed_json:,}")
    print(f"Other invalid rows: {invalid_rows:,}")

    return daily


# ============================================================
# 2. PREPARE DAILY SERIES
# ============================================================

def prepare_series(daily):

    full_dates = pd.date_range(
        YEAR_START, YEAR_END, freq="D"
    )

    series = {}

    for country in COUNTRIES:

        country_data = daily[
            daily["country"] == country
        ].set_index("date")

        # Missing dates remain NaN, not zero.
        tone = country_data["net_tone"].reindex(full_dates)

        series[country] = tone

    return series


# ============================================================
# 3. CALCULATE EVENT EFFECT
# ============================================================

def calculate_effect(series, center_date):
    """
    Compares the mean daily tone in:
        Before: 5 days before the event
        After:  5 days after the event

    The event day itself is excluded.

    Returns None if either side has fewer than
    MIN_VALID_DAYS valid observations.
    """

    before_start = center_date - pd.Timedelta(days=WINDOW)
    before_end = center_date - pd.Timedelta(days=1)

    after_start = center_date + pd.Timedelta(days=1)
    after_end = center_date + pd.Timedelta(days=WINDOW)

    before = series.loc[before_start:before_end].dropna()
    after = series.loc[after_start:after_end].dropna()

    if (
        len(before) < MIN_VALID_DAYS
        or len(after) < MIN_VALID_DAYS
    ):
        return None

    mean_before = before.mean()
    mean_after = after.mean()

    return {
        "mean_before": mean_before,
        "mean_after": mean_after,
        "change": mean_after - mean_before,
        "days_before": len(before),
        "days_after": len(after),
    }


# ============================================================
# 4. GENERATE PLACEBO DATES
# ============================================================

def overlaps_real_event_window(candidate_date):
    """
    Excludes placebo dates whose +/- WINDOW calendar-day
    windows overlap any real event's +/- WINDOW window.

    The center day is excluded from the calculation itself,
    but the full window is used for overlap prevention.
    """

    for real_date in EVENTS.values():

        distance = abs((candidate_date - real_date).days)

        if distance <= 2 * WINDOW:
            return True

    return False


def generate_placebo_dates(event_date):

    start_date = event_date - pd.Timedelta(
        days=PLACEBO_LOOKBACK
    )

    candidates = pd.date_range(
        start_date,
        event_date - pd.Timedelta(days=1),
        freq="D"
    )

    eligible = [
        date for date in candidates
        if not overlaps_real_event_window(date)
    ]

    return eligible


# ============================================================
# 5. PLACEBO TEST
# ============================================================

def calculate_placebo_results(series, event_date):

    placebo_dates = generate_placebo_dates(event_date)

    placebo_changes = []

    for date in placebo_dates:

        result = calculate_effect(series, date)

        if result is not None:
            placebo_changes.append(result["change"])

    return np.array(placebo_changes, dtype=float)


def empirical_p_value(real_change, placebo_changes):
    """
    Two-sided empirical p-value with +1 correction.
    """

    if len(placebo_changes) == 0:
        return np.nan

    extreme = np.sum(
        np.abs(placebo_changes) >= abs(real_change)
    )

    return (extreme + 1) / (len(placebo_changes) + 1)


def upper_tail_p_value(real_change, placebo_changes):

    if len(placebo_changes) == 0:
        return np.nan

    extreme = np.sum(placebo_changes >= real_change)

    return (extreme + 1) / (len(placebo_changes) + 1)


def lower_tail_p_value(real_change, placebo_changes):

    if len(placebo_changes) == 0:
        return np.nan

    extreme = np.sum(placebo_changes <= real_change)

    return (extreme + 1) / (len(placebo_changes) + 1)


# ============================================================
# 6. NON-OVERLAPPING PLACEBO SCHEDULES
# ============================================================

def generate_nonoverlap_schedules(placebo_dates):
    """
    Generates alternative schedules in which placebo
    event dates are at least 2*WINDOW+1 days apart.

    Each schedule is analyzed separately.
    Schedules are NOT independent of one another.
    """

    dates = sorted(placebo_dates)

    min_distance = 2 * WINDOW + 1

    schedules = []

    for offset in range(
        min(N_SCHEDULES, len(dates))
    ):

        schedule = []
        last_date = None

        for date in dates[offset:]:

            if (
                last_date is None
                or (date - last_date).days >= min_distance
            ):
                schedule.append(date)
                last_date = date

        if schedule:
            schedules.append(schedule)

    return schedules


# ============================================================
# 7. RUN ANALYSIS
# ============================================================

def run_analysis():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    daily = load_daily_tone()

    # Save daily tone values.
    daily.to_csv(
        OUTPUT_DIR / "daily_tone.csv",
        index=False
    )

    series_by_country = prepare_series(daily)

    main_results = []
    nonoverlap_results = []

    print("\nStarting event analysis...")

    for event_name, event_date in EVENTS.items():

        print(f"\nEvent: {event_name} ({event_date.date()})")

        placebo_dates = generate_placebo_dates(event_date)

        schedules = generate_nonoverlap_schedules(
            placebo_dates
        )

        for country in COUNTRIES:

            series = series_by_country[country]

            real = calculate_effect(series, event_date)

            if real is None:

                print(
                    f"  {country}: insufficient daily "
                    "observations around the real event."
                )
                continue

            placebo = calculate_placebo_results(
                series, event_date
            )

            if len(placebo) == 0:

                print(
                    f"  {country}: no valid placebo observations."
                )
                continue

            p_two = empirical_p_value(
                real["change"], placebo
            )

            p_upper = upper_tail_p_value(
                real["change"], placebo
            )

            p_lower = lower_tail_p_value(
                real["change"], placebo
            )

            result = {
                "Event": event_name,
                "Date": event_date.date(),
                "Country": country,

                "Mean before": real["mean_before"],
                "Mean after": real["mean_after"],

                "Change (pp)": real["change"] * 100,

                "Days before": real["days_before"],
                "Days after": real["days_after"],

                "Placebo dates": len(placebo),

                "Placebo median (pp)": np.median(placebo) * 100,

                "Placebo 2.5th percentile (pp)": (
                    np.percentile(placebo, 2.5) * 100
                ),

                "Placebo 97.5th percentile (pp)": (
                    np.percentile(placebo, 97.5) * 100
                ),

                "Two-sided p-value": p_two,
                "Upper-tail p-value": p_upper,
                "Lower-tail p-value": p_lower,
            }

            main_results.append(result)

            print(
                f"  {country}: "
                f"{real['change'] * 100:+.2f} pp, "
                f"placebo n={len(placebo)}, "
                f"p={p_two:.4f}"
            )

            # ------------------------------------------------
            # Non-overlapping robustness check
            # ------------------------------------------------

            for schedule_number, schedule in enumerate(
                schedules, start=1
            ):

                schedule_changes = []

                for placebo_date in schedule:

                    placebo_effect = calculate_effect(
                        series, placebo_date
                    )

                    if placebo_effect is not None:
                        schedule_changes.append(
                            placebo_effect["change"]
                        )

                schedule_changes = np.array(
                    schedule_changes, dtype=float
                )

                if len(schedule_changes) == 0:
                    continue

                p_schedule = empirical_p_value(
                    real["change"],
                    schedule_changes
                )

                nonoverlap_results.append({
                    "Event": event_name,
                    "Date": event_date.date(),
                    "Country": country,

                    "Schedule": schedule_number,
                    "Placebo dates": len(schedule_changes),

                    "Real change (pp)": (
                        real["change"] * 100
                    ),

                    "Placebo median (pp)": (
                        np.median(schedule_changes) * 100
                    ),

                    "Placebo 2.5th percentile (pp)": (
                        np.percentile(schedule_changes, 2.5) * 100
                    ),

                    "Placebo 97.5th percentile (pp)": (
                        np.percentile(schedule_changes, 97.5) * 100
                    ),

                    "Two-sided p-value": p_schedule,
                })

    # ========================================================
    # 8. SAVE RESULTS
    # ========================================================

    main_df = pd.DataFrame(main_results)

    nonoverlap_df = pd.DataFrame(nonoverlap_results)

    main_df.to_csv(
        OUTPUT_DIR / "tone_results.csv",
        index=False
    )

    nonoverlap_df.to_csv(
        OUTPUT_DIR / "nonoverlap_check.csv",
        index=False
    )

    # Summary of non-overlapping schedules.
    if not nonoverlap_df.empty:

        summary = (
            nonoverlap_df
            .groupby(["Event", "Country"])
            .agg(
                Schedules=("Schedule", "count"),
                Min_p=("Two-sided p-value", "min"),
                Median_p=("Two-sided p-value", "median"),
                Max_p=("Two-sided p-value", "max"),
                Min_placebo_dates=("Placebo dates", "min"),
                Max_placebo_dates=("Placebo dates", "max"),
                Max_placebo_97_5th=(
                    "Placebo 97.5th percentile (pp)", "max"
                ),
            )
            .reset_index()
        )

        summary.to_csv(
            OUTPUT_DIR / "nonoverlap_summary.csv",
            index=False
        )

    print("\n========================================")
    print("ANALYSIS COMPLETED")
    print("========================================")

    print(f"Results saved to: {OUTPUT_DIR}")

    print("\nMain results:")
    print(main_df.to_string(index=False))

    if not nonoverlap_df.empty:
        print("\nNon-overlap summary:")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    run_analysis()
