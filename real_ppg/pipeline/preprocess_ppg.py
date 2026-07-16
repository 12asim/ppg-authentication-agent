from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, detrend

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_DIR = PROJECT_ROOT / config.DATASET_DIRS[config.DATASET_ARFINA]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / config.OUTPUTS_PRIVATE_DIR / "real_ppg"


def relative_path(path):
    path = Path(path)

    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_path(path):
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def load_ppg_csv(path):
    df = pd.read_csv(path, header=None, names=["time", "ppg"])

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["ppg"] = pd.to_numeric(df["ppg"], errors="coerce")

    return df.dropna().sort_values("time").reset_index(drop=True)


def estimate_sampling_rate(time_values):
    time_values = pd.to_numeric(pd.Series(time_values), errors="coerce").dropna()

    if len(time_values) < 3:
        return None

    diffs = time_values.diff().dropna()
    diffs = diffs[diffs > 0]

    if diffs.empty:
        return None

    median_dt = float(diffs.median())

    if median_dt <= 0:
        return None

    return 1.0 / median_dt


def normalize_minmax(signal):
    signal = np.asarray(signal, dtype=float)

    signal_min = np.nanmin(signal)
    signal_max = np.nanmax(signal)

    if signal_max == signal_min:
        return np.zeros_like(signal)

    return (signal - signal_min) / (signal_max - signal_min)


def mad_clip(signal, threshold=5.0):
    signal = np.asarray(signal, dtype=float)

    median = np.nanmedian(signal)
    mad = np.nanmedian(np.abs(signal - median))

    if mad == 0:
        return signal.copy()

    lower = median - threshold * mad
    upper = median + threshold * mad

    return np.clip(signal, lower, upper)


def bandpass_filter(signal, fs, lowcut=0.7, highcut=4.0, order=4):
    signal = np.asarray(signal, dtype=float)

    nyquist = 0.5 * fs
    low = max(lowcut / nyquist, 0.001)
    high = min(highcut / nyquist, 0.999)

    b, a = butter(order, [low, high], btype="band")

    return filtfilt(b, a, signal)


def preprocess_signal(df):
    if len(df) < 10:
        raise ValueError("Not enough rows to preprocess.")

    fs = estimate_sampling_rate(df["time"])

    if fs is None:
        raise ValueError("Could not estimate sampling rate.")

    raw_ppg = df["ppg"].to_numpy(dtype=float)
    clipped_ppg = mad_clip(raw_ppg)
    detrended_ppg = detrend(clipped_ppg)

    try:
        filtered_ppg = bandpass_filter(detrended_ppg, fs=fs)
        filter_status = "bandpass"
    except ValueError:
        filtered_ppg = detrended_ppg
        filter_status = "detrended_only"

    normalized_ppg = normalize_minmax(filtered_ppg)

    processed = pd.DataFrame(
        {
            "time": df["time"].to_numpy(dtype=float),
            "raw_ppg": raw_ppg,
            "clipped_ppg": clipped_ppg,
            "detrended_ppg": detrended_ppg,
            "filtered_ppg": filtered_ppg,
            "normalized_ppg": normalized_ppg,
        }
    )

    metadata = {
        "estimated_fs_hz": float(fs),
        "duration_seconds": float(df["time"].max() - df["time"].min()),
        "row_count": int(len(df)),
        "filter_status": filter_status,
    }

    return processed, metadata


def preprocess_one_file(input_file, output_dir):
    input_file = Path(input_file)
    output_dir = Path(output_dir)

    preprocessed_dir = output_dir / config.PREPROCESSED_DIR_NAME
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    output_csv = preprocessed_dir / f"{input_file.stem}_preprocessed.csv"

    try:
        df = load_ppg_csv(input_file)
        processed_df, metadata = preprocess_signal(df)
        processed_df.to_csv(output_csv, index=False)

        return {
            "success": True,
            "file": input_file.name,
            "input_path": relative_path(input_file),
            "output_csv": relative_path(output_csv),
            "rows": metadata["row_count"],
            "duration_seconds": metadata["duration_seconds"],
            "estimated_fs_hz": metadata["estimated_fs_hz"],
            "filter_status": metadata["filter_status"],
            "raw_min": float(processed_df["raw_ppg"].min()),
            "raw_max": float(processed_df["raw_ppg"].max()),
            "normalized_min": float(processed_df["normalized_ppg"].min()),
            "normalized_max": float(processed_df["normalized_ppg"].max()),
            "message": "Preprocessed successfully.",
        }

    except Exception as error:
        return {
            "success": False,
            "file": input_file.name,
            "input_path": relative_path(input_file),
            "output_csv": relative_path(output_csv),
            "rows": None,
            "duration_seconds": None,
            "estimated_fs_hz": None,
            "filter_status": None,
            "raw_min": None,
            "raw_max": None,
            "normalized_min": None,
            "normalized_max": None,
            "message": str(error),
        }


def find_ppg_files(input_dir):
    input_dir = Path(input_dir)

    named_files = sorted(input_dir.glob("*_PPG.csv"))

    if named_files:
        return named_files

    return sorted(input_dir.glob("*.csv"))


def preprocess_dataset(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        return {
            "success": False,
            "message": f"Input directory does not exist: {relative_path(input_dir)}",
        }

    files = find_ppg_files(input_dir)

    if not files:
        return {
            "success": False,
            "message": f"No CSV files found in input directory: {relative_path(input_dir)}",
        }

    results = [
        preprocess_one_file(
            input_file=input_file,
            output_dir=output_dir,
        )
        for input_file in files
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "preprocessing_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False)

    successful = [item for item in results if item.get("success")]
    failed = [item for item in results if not item.get("success")]

    return {
        "success": len(successful) > 0,
        "input_dir": relative_path(input_dir),
        "output_dir": relative_path(output_dir),
        "summary_path": relative_path(summary_path),
        "processed_files": int(len(successful)),
        "failed_files": int(len(failed)),
        "total_files": int(len(files)),
        "failed_preview": failed[:5],
    }


def print_json(data):
    print(json.dumps(data, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(description="Preprocess standardized PPG CSV files.")

    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Folder containing standardized PPG CSV files.",
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder where preprocessing outputs will be saved.",
    )

    parser.add_argument(
        "--file",
        default=None,
        help="Optional single PPG CSV file to preprocess.",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Accepted for compatibility. The default behavior is to process all files unless --file is used.",
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Accepted for compatibility. Plot display is no longer used.",
    )

    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)

    if args.file:
        input_file = resolve_path(args.file)
        result = preprocess_one_file(input_file=input_file, output_dir=output_dir)

        summary_path = output_dir / "preprocessing_summary.csv"
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([result]).to_csv(summary_path, index=False)

        result["summary_path"] = relative_path(summary_path)
        print_json(result)
        return

    result = preprocess_dataset(
        input_dir=resolve_path(args.input_dir),
        output_dir=output_dir,
    )

    print_json(result)


if __name__ == "__main__":
    main()
