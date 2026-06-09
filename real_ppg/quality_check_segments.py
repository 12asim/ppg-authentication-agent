from pathlib import Path
import shutil
import argparse

import numpy as np
import pandas as pd
from scipy.signal import welch


"""
quality_check_segments.py

Purpose:
    Remove bad PPG segments before feature extraction and model training.

Why:
    Some segments can be flat, noisy, too short, or have weak PPG-like signal.
    Training models on bad segments can create misleading results.

Input:
    outputs_private/real_ppg_segments/*_segment_*.csv

Output:
    outputs_private/real_ppg_quality/quality_summary.csv
    outputs_private/real_ppg_good_segments/

Important:
    These quality rules are first-pass rules.
    They are not final research-validated thresholds yet.
"""


INPUT_DIR = Path("outputs_private/real_ppg_segments")
GOOD_SEGMENT_DIR = Path("outputs_private/real_ppg_good_segments")
QUALITY_DIR = Path("outputs_private/real_ppg_quality")

GOOD_SEGMENT_DIR.mkdir(parents=True, exist_ok=True)
QUALITY_DIR.mkdir(parents=True, exist_ok=True)


def estimate_sampling_rate(time_values):
    """
    Estimate sampling rate from segment time values.
    """
    time_step = time_values.diff().median()

    if time_step <= 0:
        raise ValueError("Invalid time step. Cannot estimate sampling rate.")

    return 1 / time_step


def compute_band_power_ratio(signal, fs, lowcut=0.7, highcut=4.0):
    """
    Compute how much signal power is inside expected PPG frequency range.

    Higher ratio usually means the segment has more heartbeat-like content.

    This is a simple quality signal:
        high band power ratio = probably useful
        low band power ratio = maybe flat/noisy/bad
    """
    freqs, power = welch(signal, fs=fs, nperseg=min(len(signal), 256))

    total_power = np.sum(power)

    if total_power == 0:
        return 0.0

    band_mask = (freqs >= lowcut) & (freqs <= highcut)
    band_power = np.sum(power[band_mask])

    return band_power / total_power


def check_segment_quality(segment_file):
    """
    Check whether one segment passes basic quality rules.
    """
    df = pd.read_csv(segment_file)

    required_columns = {"time", "ppg_preprocessed"}

    if not required_columns.issubset(df.columns):
        raise ValueError(f"{segment_file.name} missing required columns")

    signal = df["ppg_preprocessed"].to_numpy()
    fs = estimate_sampling_rate(df["time"])

    duration_sec = df["time"].max() - df["time"].min()
    rows = len(df)

    signal_std = float(np.std(signal))
    signal_range = float(np.max(signal) - np.min(signal))
    band_power_ratio = float(compute_band_power_ratio(signal, fs))

    # First-pass quality rules.
    enough_rows = rows >= 100
    enough_duration = duration_sec >= 8
    not_flat = signal_std > 0.01
    enough_range = signal_range > 0.05
    enough_ppg_band_power = band_power_ratio > 0.30

    passed = (
        enough_rows
        and enough_duration
        and not_flat
        and enough_range
        and enough_ppg_band_power
    )

    reasons = []

    if not enough_rows:
        reasons.append("too_few_rows")
    if not enough_duration:
        reasons.append("too_short")
    if not not_flat:
        reasons.append("too_flat")
    if not enough_range:
        reasons.append("low_range")
    if not enough_ppg_band_power:
        reasons.append("low_ppg_band_power")

    return {
        "segment_file": segment_file.name,
        "rows": rows,
        "duration_sec": duration_sec,
        "sampling_rate": fs,
        "signal_std": signal_std,
        "signal_range": signal_range,
        "band_power_ratio": band_power_ratio,
        "passed_quality_check": passed,
        "rejection_reasons": ",".join(reasons),
    }


def process_all_segments(copy_good=True):
    """
    Check all segment files.

    If copy_good=True:
        passed segments are copied into outputs_private/real_ppg_good_segments/
    """
    segment_files = sorted(INPUT_DIR.glob("*_segment_*.csv"))

    if not segment_files:
        raise FileNotFoundError(f"No segment files found in {INPUT_DIR}")

    results = []

    for segment_file in segment_files:
        try:
            result = check_segment_quality(segment_file)
            results.append(result)

            if result["passed_quality_check"] and copy_good:
                output_path = GOOD_SEGMENT_DIR / segment_file.name
                shutil.copy2(segment_file, output_path)

        except Exception as error:
            results.append({
                "segment_file": segment_file.name,
                "rows": None,
                "duration_sec": None,
                "sampling_rate": None,
                "signal_std": None,
                "signal_range": None,
                "band_power_ratio": None,
                "passed_quality_check": False,
                "rejection_reasons": f"error: {error}",
            })

    summary_df = pd.DataFrame(results)

    summary_path = QUALITY_DIR / "quality_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("Saved quality summary:", summary_path)
    print("Total segments:", len(summary_df))
    print("Passed:", int(summary_df["passed_quality_check"].sum()))
    print("Rejected:", int((~summary_df["passed_quality_check"]).sum()))

    print()
    print("Rejection reasons:")
    print(summary_df["rejection_reasons"].value_counts())

    if copy_good:
        print()
        print("Good segments copied to:", GOOD_SEGMENT_DIR)


def main():
    parser = argparse.ArgumentParser(description="Quality check PPG signal segments.")
    parser.add_argument("--no-copy", action="store_true", help="Do not copy good segments")
    args = parser.parse_args()

    process_all_segments(copy_good=not args.no_copy)


if __name__ == "__main__":
    main()