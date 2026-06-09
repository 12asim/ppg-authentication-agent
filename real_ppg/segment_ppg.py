from pathlib import Path
import argparse

import pandas as pd


"""
segment_ppg.py

Purpose:
    Split each preprocessed PPG recording into smaller fixed-length segments.

Why segmentation matters:
    A model usually does not train on one full 60-70 second recording.
    Instead, it trains on shorter windows, like 10-second chunks.

Input:
    outputs_private/real_ppg/*_preprocessed.csv

Output:
    outputs_private/real_ppg_segments/*_segment_XXX.csv
    outputs_private/real_ppg_segments/segment_summary.csv

Current setting:
    window = 10 seconds
    overlap = 5 seconds

This means:
    segment 0: 0-10 sec
    segment 1: 5-15 sec
    segment 2: 10-20 sec
"""


INPUT_DIR = Path("outputs_private/real_ppg")
OUTPUT_DIR = Path("outputs_private/real_ppg_segments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def segment_file(input_file, window_sec=10, overlap_sec=5):
    """
    Segment one preprocessed CSV file.

    Each output segment keeps all columns from preprocessing, including:
        time
        ppg
        ppg_raw_normalized
        ppg_preprocessed
    """
    df = pd.read_csv(input_file)

    if "time" not in df.columns or "ppg_preprocessed" not in df.columns:
        raise ValueError(f"{input_file.name} must contain time and ppg_preprocessed columns")

    start_time = df["time"].min()
    end_time = df["time"].max()

    step_sec = window_sec - overlap_sec

    if step_sec <= 0:
        raise ValueError("overlap_sec must be smaller than window_sec")

    segments = []
    segment_index = 0
    current_start = start_time

    while current_start + window_sec <= end_time:
        current_end = current_start + window_sec

        segment = df[
            (df["time"] >= current_start) &
            (df["time"] < current_end)
        ].copy()

        if len(segment) > 0:
            segment["segment_id"] = segment_index
            segment["source_file"] = input_file.name

            output_name = f"{input_file.stem}_segment_{segment_index:03d}.csv"
            output_path = OUTPUT_DIR / output_name
            segment.to_csv(output_path, index=False)

            segments.append({
                "source_file": input_file.name,
                "segment_file": output_name,
                "segment_id": segment_index,
                "start_time": current_start,
                "end_time": current_end,
                "rows": len(segment),
                "status": "success",
            })

            segment_index += 1

        current_start += step_sec

    return segments


def process_all(window_sec=10, overlap_sec=5):
    """
    Segment all preprocessed files.
    """
    files = sorted(INPUT_DIR.glob("*_preprocessed.csv"))

    if not files:
        raise FileNotFoundError(f"No preprocessed CSV files found in {INPUT_DIR}")

    summary = []

    for file in files:
        try:
            print("Segmenting:", file.name)
            file_segments = segment_file(file, window_sec, overlap_sec)
            summary.extend(file_segments)
        except Exception as error:
            print("Failed:", file.name, error)
            summary.append({
                "source_file": file.name,
                "segment_file": "",
                "segment_id": "",
                "start_time": "",
                "end_time": "",
                "rows": "",
                "status": "failed",
                "error_message": str(error),
            })

    summary_df = pd.DataFrame(summary)
    summary_path = OUTPUT_DIR / "segment_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print()
    print("Saved segment summary:", summary_path)
    print("Total segments:", len(summary_df[summary_df["status"] == "success"]))


def main():
    parser = argparse.ArgumentParser(description="Segment preprocessed PPG signals.")
    parser.add_argument("--window", type=float, default=10, help="Window length in seconds")
    parser.add_argument("--overlap", type=float, default=5, help="Overlap length in seconds")
    args = parser.parse_args()

    process_all(window_sec=args.window, overlap_sec=args.overlap)


if __name__ == "__main__":
    main()