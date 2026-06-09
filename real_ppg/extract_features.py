from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch
from scipy.stats import skew, kurtosis


INPUT_DIR = Path("outputs_private/real_ppg_good_segments")
OUTPUT_DIR = Path("outputs_private/real_ppg_features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def estimate_sampling_rate(time_values):
    time_step = time_values.diff().median()

    if time_step <= 0:
        raise ValueError("Invalid time step. Cannot estimate sampling rate.")

    return 1 / time_step


def get_subject_id(df, segment_file):
    """
    Temporary label logic:
    Uses the file number as the subject ID, for example:
    001_R0_PPG_preprocessed_segment_000.csv -> subject_id = 001

    This needs to be confirmed with Arfina later.
    """
    if "source_file" in df.columns:
        source_name = str(df["source_file"].iloc[0])
    else:
        source_name = segment_file.name

    return source_name.split("_")[0]


def compute_frequency_features(signal, fs):
    freqs, power = welch(signal, fs=fs, nperseg=min(len(signal), 256))

    total_power = np.sum(power)

    if total_power == 0:
        return {
            "dominant_frequency": 0.0,
            "ppg_band_power_ratio": 0.0,
        }

    dominant_frequency = freqs[np.argmax(power)]

    band_mask = (freqs >= 0.7) & (freqs <= 4.0)
    band_power = np.sum(power[band_mask])
    ppg_band_power_ratio = band_power / total_power

    return {
        "dominant_frequency": float(dominant_frequency),
        "ppg_band_power_ratio": float(ppg_band_power_ratio),
    }


def compute_peak_features(signal, fs):
    """
    Simple peak features.
    Distance prevents counting tiny repeated noise peaks.
    """
    min_distance = int(0.3 * fs)

    peaks, _ = find_peaks(signal, distance=min_distance)

    duration_sec = len(signal) / fs

    if duration_sec <= 0:
        peak_rate_per_min = 0.0
    else:
        peak_rate_per_min = len(peaks) / duration_sec * 60

    if len(peaks) >= 2:
        peak_intervals = np.diff(peaks) / fs
        mean_peak_interval = float(np.mean(peak_intervals))
        std_peak_interval = float(np.std(peak_intervals))
    else:
        mean_peak_interval = 0.0
        std_peak_interval = 0.0

    return {
        "peak_count": int(len(peaks)),
        "peak_rate_per_min": float(peak_rate_per_min),
        "mean_peak_interval": mean_peak_interval,
        "std_peak_interval": std_peak_interval,
    }


def extract_features_from_segment(segment_file):
    df = pd.read_csv(segment_file)

    if "time" not in df.columns or "ppg_preprocessed" not in df.columns:
        raise ValueError(f"{segment_file.name} missing time or ppg_preprocessed column")

    signal = df["ppg_preprocessed"].to_numpy()
    fs = estimate_sampling_rate(df["time"])
    subject_id = get_subject_id(df, segment_file)

    duration_sec = df["time"].max() - df["time"].min()

    features = {
        "segment_file": segment_file.name,
        "subject_id": subject_id,
        "label": subject_id,
        "rows": len(df),
        "duration_sec": float(duration_sec),
        "sampling_rate": float(fs),

        "mean": float(np.mean(signal)),
        "std": float(np.std(signal)),
        "min": float(np.min(signal)),
        "max": float(np.max(signal)),
        "range": float(np.max(signal) - np.min(signal)),
        "median": float(np.median(signal)),
        "rms": float(np.sqrt(np.mean(signal ** 2))),
        "skewness": float(skew(signal)),
        "kurtosis": float(kurtosis(signal)),
    }

    features.update(compute_peak_features(signal, fs))
    features.update(compute_frequency_features(signal, fs))

    return features


def process_all_segments():
    segment_files = sorted(INPUT_DIR.glob("*_segment_*.csv"))

    if not segment_files:
        raise FileNotFoundError(f"No good segment files found in {INPUT_DIR}")

    rows = []

    for segment_file in segment_files:
        try:
            print("Extracting:", segment_file.name)
            rows.append(extract_features_from_segment(segment_file))
        except Exception as error:
            print("Failed:", segment_file.name, error)

    feature_df = pd.DataFrame(rows)

    output_path = OUTPUT_DIR / "ppg_segment_features.csv"
    feature_df.to_csv(output_path, index=False)

    print()
    print("Saved feature table:", output_path)
    print("Rows:", len(feature_df))
    print("Subjects:", feature_df["subject_id"].nunique())


def main():
    parser = argparse.ArgumentParser(description="Extract baseline features from good PPG segments.")
    parser.parse_args()

    process_all_segments()


if __name__ == "__main__":
    main()