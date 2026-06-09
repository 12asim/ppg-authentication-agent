from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, detrend


"""
preprocess_arfina_basic.py

Purpose:
    Load Arfina's processed PPG CSV files and apply a basic preprocessing pipeline.

Input:
    data_private/arfina_processed/data/*.csv

Each input CSV has no headers and two columns:
    column 1 = time
    column 2 = PPG signal value

Output:
    outputs_private/real_ppg/

For each file:
    - preprocessed CSV
    - raw-vs-preprocessed plot

Why preprocessing matters:
    Raw PPG signals can have baseline drift, noise, motion artifacts, and huge values.
    Preprocessing cleans the signal before segmentation and feature extraction.

Important:
    This is a baseline adaptation of Arfina's preprocessing idea.
    It is not final research-validated preprocessing yet.
"""


DATA_DIR = Path("data_private/arfina_processed/data")
OUTPUT_DIR = Path("outputs_private/real_ppg")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_ppg_csv(path):
    """
    Load one PPG CSV file.

    The files do not have headers, so we manually name the columns:
        time = timestamp in seconds
        ppg = PPG signal value
    """
    df = pd.read_csv(path, header=None, names=["time", "ppg"])

    # Remove missing rows, just in case.
    df = df.dropna()

    # Make sure the data is ordered by time.
    df = df.sort_values("time")

    return df


def estimate_sampling_rate(time_values):
    """
    Estimate sampling rate from the time column.

    Example:
        If time step is about 0.071429 seconds,
        sampling rate is about 1 / 0.071429 = 14 Hz.
    """
    time_step = time_values.diff().median()

    if time_step <= 0:
        raise ValueError("Invalid time step. Cannot estimate sampling rate.")

    return 1 / time_step


def normalize_minmax(signal):
    """
    Scale signal values to the 0-1 range.

    This does not change the shape of the signal.
    It only makes values easier to compare and plot.
    """
    signal = np.asarray(signal)
    signal_min = np.min(signal)
    signal_max = np.max(signal)

    if signal_max == signal_min:
        return signal

    return (signal - signal_min) / (signal_max - signal_min)


def mad_clip(signal, threshold=5.0):
    """
    Clip extreme outliers using Median Absolute Deviation.

    Why:
        Some PPG signals have sudden jumps/spikes.
        If we filter directly after those jumps, the filter can create artifacts.

    This step reduces extreme values before filtering.
    """
    signal = np.asarray(signal)

    median = np.median(signal)
    mad = np.median(np.abs(signal - median))

    if mad == 0:
        return signal

    robust_std = 1.4826 * mad
    lower = median - threshold * robust_std
    upper = median + threshold * robust_std

    return np.clip(signal, lower, upper)


def bandpass_filter(signal, fs, lowcut=0.7, highcut=4.0, order=4):
    """
    Apply a bandpass filter.

    For PPG, useful heartbeat-related information is usually in a limited
    frequency range. This filter keeps frequencies between lowcut and highcut.

    Current range:
        0.7 Hz to 4.0 Hz

    Rough meaning:
        0.7 Hz = 42 beats/min
        4.0 Hz = 240 beats/min
    """
    nyquist = 0.5 * fs

    if highcut >= nyquist:
        raise ValueError(f"highcut={highcut} must be lower than Nyquist={nyquist}")

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype="band")

    # filtfilt filters forward and backward to reduce phase shift.
    return filtfilt(b, a, signal)


def preprocess_ppg(df):
    """
    Main preprocessing function for one signal.

    Steps:
        1. Estimate sampling rate
        2. Clip extreme artifacts
        3. Detrend signal
        4. Bandpass filter
        5. Normalize final signal
    """
    fs = estimate_sampling_rate(df["time"])

    raw = df["ppg"].to_numpy()

    clipped = mad_clip(raw)
    detrended = detrend(clipped)
    filtered = bandpass_filter(detrended, fs)
    normalized = normalize_minmax(filtered)

    result = df.copy()

    # Keep intermediate columns so we can inspect what each step did.
    result["ppg_raw_normalized"] = normalize_minmax(raw)
    result["ppg_clipped"] = clipped
    result["ppg_detrended"] = detrended
    result["ppg_filtered"] = filtered
    result["ppg_preprocessed"] = normalized

    return result, fs


def plot_raw_vs_preprocessed(df, file_stem, show_plot=True):
    """
    Save a plot comparing raw normalized signal vs preprocessed signal.

    This is useful for visual debugging.
    """
    plt.figure(figsize=(10, 4))
    plt.plot(df["time"], df["ppg_raw_normalized"], label="Raw normalized")
    plt.plot(df["time"], df["ppg_preprocessed"], label="Preprocessed")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized PPG")
    plt.title(file_stem)
    plt.legend()
    plt.tight_layout()

    output_plot = OUTPUT_DIR / f"{file_stem}_raw_vs_preprocessed.png"
    plt.savefig(output_plot)

    if show_plot:
        plt.show()
    else:
        plt.close()

    return output_plot


def process_file(input_file, show_plot=True):
    """
    Preprocess one file and save outputs.
    """
    df = load_ppg_csv(input_file)
    processed, fs = preprocess_ppg(df)

    output_csv = OUTPUT_DIR / f"{input_file.stem}_preprocessed.csv"
    processed.to_csv(output_csv, index=False)

    output_plot = plot_raw_vs_preprocessed(
        processed,
        input_file.stem,
        show_plot=show_plot,
    )

    print("Input file:", input_file)
    print("Estimated sampling rate:", fs)
    print("Saved CSV:", output_csv)
    print("Saved plot:", output_plot)
    print()

    return {
        "file": input_file.name,
        "rows": len(df),
        "duration_sec": df["time"].max() - df["time"].min(),
        "sampling_rate": fs,
        "output_csv": str(output_csv),
        "output_plot": str(output_plot),
        "status": "success",
        "error_message": "",
    }


def process_all_files(show_plot=True):
    """
    Preprocess every PPG CSV file in the private data folder.
    """
    files = sorted(DATA_DIR.glob("*_PPG.csv"))

    if not files:
        raise FileNotFoundError(f"No PPG CSV files found in {DATA_DIR}")

    summary = []

    for input_file in files:
        try:
            result = process_file(input_file, show_plot=show_plot)
            summary.append(result)
        except Exception as error:
            print("Failed:", input_file.name, error)
            print()

            summary.append({
                "file": input_file.name,
                "rows": None,
                "duration_sec": None,
                "sampling_rate": None,
                "output_csv": "",
                "output_plot": "",
                "status": "failed",
                "error_message": str(error),
            })

    summary_df = pd.DataFrame(summary)
    summary_path = OUTPUT_DIR / "preprocessing_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("Saved summary:", summary_path)


def main():
    """
    Command-line interface.

    Examples:
        Process one file:
            python real_ppg/preprocess_arfina_basic.py --file 001_R0_PPG.csv

        Process all files without opening plots:
            python real_ppg/preprocess_arfina_basic.py --all --no-show
    """
    parser = argparse.ArgumentParser(
        description="Basic PPG preprocessing adapted from Arfina's pipeline idea."
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="PPG CSV filename, example: 001_R0_PPG.csv")
    group.add_argument("--all", action="store_true", help="Preprocess all PPG CSV files")

    parser.add_argument("--no-show", action="store_true", help="Save plots without opening windows")

    args = parser.parse_args()
    show_plot = not args.no_show

    if args.file:
        input_file = DATA_DIR / args.file

        if not input_file.exists():
            raise FileNotFoundError(f"Could not find file: {input_file}")

        process_file(input_file, show_plot=show_plot)

    elif args.all:
        process_all_files(show_plot=show_plot)


if __name__ == "__main__":
    main()