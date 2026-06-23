#!/usr/bin/env python3
"""
Clean and prepare OpenLane parameter sweep results for ML PPA prediction.

Handles:
- Duplicate rows per (design, tag) — picks the "best" (most complete) row
- '-1' and 'N/A' placeholders -> NaN
- Derives a binary 'feasible' (PASS/FAIL) label
- Outputs sweep_clean.csv + summary stats

Usage:
    python3 clean_sweep_data.py ~/OpenLane/sweep_results.csv sweep_clean.csv
"""

import sys
import pandas as pd
import numpy as np

NUMERIC_COLS = [
    "clock_period", "freq_mhz", "core_util", "density", "synth_strategy",
    "wns", "spef_wns", "tns", "spef_tns",
    "core_area_um2", "cell_count", "critical_path_ns",
    "power_typical_internal_uW", "power_typical_switching_uW",
    "power_typical_leakage_uW"
]

PLACEHOLDER_VALUES = {"-1", "N/A", "n/a", "NA", ""}


def load_and_normalize(path):
    df = pd.read_csv(path, dtype=str)  # read everything as string first
    df.columns = [c.strip() for c in df.columns]

    # Replace placeholders with NaN across numeric columns
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda v: np.nan if (pd.isna(v) or str(v).strip() in PLACEHOLDER_VALUES) else v
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # status -> normalize to PASS/FAIL boolean
    df["status"] = df["status"].astype(str).str.strip().str.upper()
    df["feasible"] = (df["status"] == "PASS").astype(int)

    return df


def row_completeness_score(row):
    """Higher score = more usable numeric data present."""
    return row[NUMERIC_COLS].notna().sum()


def dedup_rows(df):
    """
    For duplicate (design, tag) rows, keep the most complete one.
    Tie-break: prefer PASS over FAIL, then prefer the first occurrence.
    """
    df = df.copy()
    df["_completeness"] = df.apply(row_completeness_score, axis=1)
    df["_pass_priority"] = (df["status"] == "PASS").astype(int)
    df["_orig_order"] = range(len(df))

    df_sorted = df.sort_values(
        by=["_completeness", "_pass_priority", "_orig_order"],
        ascending=[False, False, True]
    )

    dedup = df_sorted.drop_duplicates(subset=["design", "tag"], keep="first")
    dedup = dedup.sort_values(by="_orig_order")
    dedup = dedup.drop(columns=["_completeness", "_pass_priority", "_orig_order"])
    return dedup.reset_index(drop=True)


def add_derived_features(df):
    df = df.copy()

    # Total power (sum of internal + switching + leakage), only where available
    power_cols = ["power_typical_internal_uW", "power_typical_switching_uW", "power_typical_leakage_uW"]
    if all(c in df.columns for c in power_cols):
        df["power_total_uW"] = df[power_cols].sum(axis=1, skipna=False)

    # Whether timing was actually met among PASS rows (wns >= 0)
    df["timing_met"] = np.where(
        df["wns"].notna(),
        (df["wns"] >= 0).astype(int),
        np.nan
    )

    # Synthesis strategy as categorical
    if "synth_strategy" in df.columns:
        df["synth_strategy"] = df["synth_strategy"].astype("Int64")

    return df


def print_summary(df):
    print("=" * 60)
    print(f"Total rows after dedup: {len(df)}")
    print("=" * 60)

    print("\n--- Pass/Fail counts per design ---")
    print(df.groupby("design")["feasible"].value_counts().unstack(fill_value=0))

    print("\n--- Pass rate per design ---")
    print(df.groupby("design")["feasible"].mean().round(3))

    print("\n--- Pass rate per design x clock_period ---")
    pivot = df.groupby(["design", "clock_period"])["feasible"].mean().round(3)
    print(pivot)

    print("\n--- Rows with missing PPA data but marked feasible (should be ~0) ---")
    issue = df[(df["feasible"] == 1) & (df["wns"].isna())]
    print(f"Count: {len(issue)}")
    if len(issue) > 0:
        print(issue[["design", "tag", "status"]].head(10))

    print("\n--- Overall numeric column missingness (%) ---")
    miss = (df[NUMERIC_COLS].isna().mean() * 100).round(1)
    print(miss)


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 clean_sweep_data.py <input_csv> [output_csv]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "sweep_clean.csv"

    print(f"Loading {input_path} ...")
    df = load_and_normalize(input_path)
    print(f"Raw rows: {len(df)}")

    df = dedup_rows(df)
    print(f"Rows after dedup: {len(df)}")

    df = add_derived_features(df)

    df.to_csv(output_path, index=False)
    print(f"\nSaved cleaned data to {output_path}")

    print_summary(df)


if __name__ == "__main__":
    main()
