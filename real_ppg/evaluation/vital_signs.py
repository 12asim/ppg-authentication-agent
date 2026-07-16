from pathlib import Path
import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_value):
    path = Path(path_value).expanduser()

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def relative_path(path_value):
    path = Path(path_value)

    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def clean_float(value, digits=5):
    if value is None:
        return None

    try:
        value = float(value)
    except Exception:
        return None

    if not math.isfinite(value):
        return None

    return round(value, digits)


def safe_string(value, default="unknown"):
    if value is None:
        return default

    try:
        if pd.isna(value):
            return default
    except Exception:
        pass

    text = str(value).strip()

    if not text:
        return default

    return text


def find_existing_path(path_value, pipeline_root):
    if path_value is None:
        return None

    path_text = safe_string(path_value, default="")

    if not path_text:
        return None

    raw_path = Path(path_text).expanduser()

    candidates = []

    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append(PROJECT_ROOT / raw_path)
        candidates.append(pipeline_root / raw_path)
        candidates.append(pipeline_root.parent / raw_path)
        candidates.append(raw_path)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def numeric_array(series):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def estimate_sampling_rate(time_values, signal_length, default_fs):
    if time_values is None or len(time_values) < 3:
        return float(default_fs), None, "default_fs_used_no_time_column"

    time_values = np.asarray(time_values, dtype=float)
    time_values = time_values[np.isfinite(time_values)]

    if len(time_values) < 3:
        return float(default_fs), None, "default_fs_used_invalid_time_column"

    diffs = np.diff(time_values)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]

    if len(diffs) == 0:
        return float(default_fs), None, "default_fs_used_non_increasing_time"

    median_dt = float(np.median(diffs))

    if median_dt <= 0:
        return float(default_fs), None, "default_fs_used_bad_time_step"

    fs = 1.0 / median_dt

    # If time is actually sample index 0,1,2,... then fs will look like 1 Hz.
    # For our dataset, that is usually not plausible, so we fall back to default_fs.
    if fs < 5 and signal_length >= 50:
        return float(default_fs), None, "default_fs_used_time_looked_like_sample_index"

    if fs > 1000:
        return float(default_fs), None, "default_fs_used_unrealistic_sampling_rate"

    return float(fs), median_dt, "estimated_from_time_column"


def read_segment_csv(segment_path, default_fs):
    segment_path = Path(segment_path)

    # First try named columns.
    try:
        df_named = pd.read_csv(segment_path)
    except Exception as error:
        raise ValueError(f"Could not read segment CSV: {error}")

    lower_map = {str(col).strip().lower(): col for col in df_named.columns}

    time_candidates = [
        "time",
        "timestamp",
        "t",
        "seconds",
        "time_seconds",
    ]

    signal_candidates = [
        "ppg",
        "signal",
        "value",
        "clean_ppg",
        "ppg_clean",
        "filtered_ppg",
        "pulse",
    ]

    time_col = None
    signal_col = None

    for name in time_candidates:
        if name in lower_map:
            time_col = lower_map[name]
            break

    for name in signal_candidates:
        if name in lower_map:
            signal_col = lower_map[name]
            break

    if signal_col is not None:
        signal = pd.to_numeric(df_named[signal_col], errors="coerce").to_numpy(dtype=float)

        if time_col is not None:
            time_values = pd.to_numeric(df_named[time_col], errors="coerce").to_numpy(dtype=float)
        else:
            time_values = None

    else:
        # Fallback for no-header CSVs.
        df_raw = pd.read_csv(segment_path, header=None)

        if df_raw.shape[1] >= 2:
            time_values = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
            signal = pd.to_numeric(df_raw.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
        elif df_raw.shape[1] == 1:
            time_values = None
            signal = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
        else:
            raise ValueError("Segment CSV has no usable columns.")

    valid_mask = np.isfinite(signal)

    if time_values is not None and len(time_values) == len(signal):
        valid_mask = valid_mask & np.isfinite(time_values)
        time_values = time_values[valid_mask]
    else:
        time_values = None

    signal = signal[valid_mask]

    if len(signal) < 3:
        raise ValueError("Segment has too few valid signal samples.")

    fs, median_dt, fs_source = estimate_sampling_rate(time_values, len(signal), default_fs)

    if time_values is None or len(time_values) != len(signal):
        time_values = np.arange(len(signal), dtype=float) / fs

    return time_values, signal, fs, median_dt, fs_source


def robust_zscore(signal):
    signal = np.asarray(signal, dtype=float)

    median = np.nanmedian(signal)
    centered = signal - median

    mad = np.nanmedian(np.abs(centered))

    if np.isfinite(mad) and mad > 1e-12:
        return centered / (1.4826 * mad)

    std = np.nanstd(signal)

    if np.isfinite(std) and std > 1e-12:
        return centered / std

    return centered


def detect_peaks(signal, fs, min_hr_bpm, max_hr_bpm):
    z = robust_zscore(signal)

    if len(z) < 3 or np.nanstd(z) < 1e-8:
        return np.array([], dtype=int), None

    min_distance_samples = max(1, int(round(fs * 60.0 / max_hr_bpm)))

    # Try stricter prominence first, then loosen it.
    for prominence in [0.45, 0.35, 0.25, 0.15, 0.08]:
        peaks, _ = find_peaks(
            z,
            distance=min_distance_samples,
            prominence=prominence,
        )

        if len(peaks) >= 3:
            return peaks, prominence

    peaks, _ = find_peaks(
        z,
        distance=min_distance_samples,
        prominence=0.05,
    )

    return peaks, 0.05


def score_peak_candidate(time_values, signal, fs, polarity, min_hr_bpm, max_hr_bpm):
    working_signal = signal if polarity == "positive" else -signal

    peaks, prominence_used = detect_peaks(
        working_signal,
        fs=fs,
        min_hr_bpm=min_hr_bpm,
        max_hr_bpm=max_hr_bpm,
    )

    duration_s = float(time_values[-1] - time_values[0])

    if duration_s <= 0:
        duration_s = len(signal) / fs

    signal_std = float(np.nanstd(signal))
    signal_range = float(np.nanmax(signal) - np.nanmin(signal))

    result = {
        "polarity": polarity,
        "peaks": peaks,
        "prominence_used": prominence_used,
        "duration_s": duration_s,
        "signal_std": signal_std,
        "signal_range": signal_range,
        "peak_count": int(len(peaks)),
        "heart_rate_bpm": None,
        "heart_rate_bpm_count": None,
        "mean_pulse_interval_s": None,
        "median_pulse_interval_s": None,
        "pulse_interval_std_s": None,
        "sdnn_ms": None,
        "rmssd_ms": None,
        "pulse_interval_cv": None,
        "quality_flag": "failed",
        "quality_score": 0.0,
        "quality_reason": "",
    }

    reasons = []

    if duration_s < 5:
        reasons.append("segment shorter than 5 seconds")

    if signal_std < 1e-8 or signal_range < 1e-8:
        reasons.append("signal is nearly flat")

    if len(peaks) < 3:
        reasons.append("fewer than 3 detected peaks")

    if duration_s > 0:
        result["heart_rate_bpm_count"] = 60.0 * len(peaks) / duration_s

    if len(peaks) >= 2:
        peak_times = time_values[peaks]
        intervals = np.diff(peak_times)
        intervals = intervals[np.isfinite(intervals) & (intervals > 0)]

        if len(intervals) > 0:
            mean_interval = float(np.mean(intervals))
            median_interval = float(np.median(intervals))
            std_interval = float(np.std(intervals, ddof=1)) if len(intervals) > 1 else 0.0

            result["mean_pulse_interval_s"] = mean_interval
            result["median_pulse_interval_s"] = median_interval
            result["pulse_interval_std_s"] = std_interval
            result["heart_rate_bpm"] = 60.0 / mean_interval if mean_interval > 0 else None
            result["sdnn_ms"] = std_interval * 1000.0
            result["pulse_interval_cv"] = std_interval / mean_interval if mean_interval > 0 else None

            if len(intervals) > 1:
                successive_diffs = np.diff(intervals)
                result["rmssd_ms"] = float(np.sqrt(np.mean(successive_diffs ** 2)) * 1000.0)
            else:
                result["rmssd_ms"] = None

    hr = result["heart_rate_bpm"]

    if hr is None:
        reasons.append("could not estimate interval-based heart rate")
    elif hr < min_hr_bpm or hr > max_hr_bpm:
        reasons.append(f"heart rate outside expected range {min_hr_bpm}-{max_hr_bpm} bpm")

    cv = result["pulse_interval_cv"]

    if cv is not None and cv > 0.35:
        reasons.append("pulse intervals are highly irregular")

    score = 1.0

    if hr is None:
        score -= 0.7
    elif hr < min_hr_bpm or hr > max_hr_bpm:
        score -= 0.45

    if cv is not None:
        score -= min(0.45, cv)

    if len(peaks) < 3:
        score -= 0.5

    if signal_range < 1e-8:
        score -= 0.5

    score = max(0.0, min(1.0, score))
    result["quality_score"] = score

    critical_failure = (
        hr is None
        or len(peaks) < 3
        or signal_range < 1e-8
        or duration_s < 3
    )

    if critical_failure:
        result["quality_flag"] = "failed"
    elif reasons:
        result["quality_flag"] = "warning"
    else:
        result["quality_flag"] = "good"

    result["quality_reason"] = "; ".join(reasons) if reasons else "ok"

    return result


def estimate_vital_signs_for_segment(segment_path, default_fs, min_hr_bpm, max_hr_bpm):
    time_values, signal, fs, median_dt, fs_source = read_segment_csv(segment_path, default_fs)

    positive = score_peak_candidate(
        time_values,
        signal,
        fs=fs,
        polarity="positive",
        min_hr_bpm=min_hr_bpm,
        max_hr_bpm=max_hr_bpm,
    )

    negative = score_peak_candidate(
        time_values,
        signal,
        fs=fs,
        polarity="negative",
        min_hr_bpm=min_hr_bpm,
        max_hr_bpm=max_hr_bpm,
    )

    candidates = [positive, negative]

    candidates = sorted(
        candidates,
        key=lambda item: (
            item["quality_flag"] == "good",
            item["quality_flag"] == "warning",
            item["quality_score"],
            item["peak_count"],
        ),
        reverse=True,
    )

    chosen = candidates[0]

    return {
        "duration_s": clean_float(chosen["duration_s"]),
        "sampling_rate_hz": clean_float(fs),
        "sampling_rate_source": fs_source,
        "median_dt_s": clean_float(median_dt),
        "selected_peak_polarity": chosen["polarity"],
        "peak_count": chosen["peak_count"],
        "peak_prominence_used": clean_float(chosen["prominence_used"]),
        "heart_rate_bpm": clean_float(chosen["heart_rate_bpm"]),
        "heart_rate_bpm_count": clean_float(chosen["heart_rate_bpm_count"]),
        "mean_pulse_interval_s": clean_float(chosen["mean_pulse_interval_s"]),
        "median_pulse_interval_s": clean_float(chosen["median_pulse_interval_s"]),
        "pulse_interval_std_s": clean_float(chosen["pulse_interval_std_s"]),
        "sdnn_ms": clean_float(chosen["sdnn_ms"]),
        "rmssd_ms": clean_float(chosen["rmssd_ms"]),
        "pulse_interval_cv": clean_float(chosen["pulse_interval_cv"]),
        "signal_std": clean_float(chosen["signal_std"]),
        "signal_range": clean_float(chosen["signal_range"]),
        "quality_flag": chosen["quality_flag"],
        "quality_score": clean_float(chosen["quality_score"]),
        "quality_reason": chosen["quality_reason"],
    }


def build_segment_index(pipeline_root):
    feature_path = pipeline_root / config.PPG_SEGMENT_FEATURES_FILENAME

    if not feature_path.exists():
        raise FileNotFoundError(f"Missing feature table: {feature_path}")

    df = pd.read_csv(feature_path)

    if "segment_file" not in df.columns:
        raise ValueError("Feature table does not contain a segment_file column.")

    return df


def summarize_by_subject(by_segment_df):
    df = by_segment_df.copy()

    df["good_vital_sign"] = (
        df["quality_flag"].eq("good")
        & df["heart_rate_bpm"].notna()
    )

    df["warning_vital_sign"] = df["quality_flag"].eq("warning")
    df["failed_vital_sign"] = df["quality_flag"].eq("failed")

    grouped = df.groupby(["subject_id", "session_id"], dropna=False)

    rows = []

    for (subject_id, session_id), group in grouped:
        good = group[group["good_vital_sign"]].copy()
        warning = group[group["warning_vital_sign"]].copy()
        failed = group[group["failed_vital_sign"]].copy()

        good_or_warning = group[
            group["quality_flag"].isin(["good", "warning"])
            & group["heart_rate_bpm"].notna()
        ].copy()

        row = {
            "subject_id": subject_id,
            "session_id": session_id,
            "total_segments": int(len(group)),
            "good_vital_segments": int(len(good)),
            "warning_vital_segments": int(len(warning)),
            "failed_vital_segments": int(len(failed)),
            "mean_quality_score": clean_float(group["quality_score"].mean()),

            # Strict values: use good segments only.
            "mean_hr_bpm_good_only": clean_float(good["heart_rate_bpm"].mean()) if len(good) else None,
            "median_hr_bpm_good_only": clean_float(good["heart_rate_bpm"].median()) if len(good) else None,
            "std_hr_bpm_good_only": clean_float(good["heart_rate_bpm"].std()) if len(good) > 1 else None,
            "min_hr_bpm_good_only": clean_float(good["heart_rate_bpm"].min()) if len(good) else None,
            "max_hr_bpm_good_only": clean_float(good["heart_rate_bpm"].max()) if len(good) else None,
            "mean_sdnn_ms_good_only": clean_float(good["sdnn_ms"].mean()) if len(good) else None,
            "mean_rmssd_ms_good_only": clean_float(good["rmssd_ms"].mean()) if len(good) else None,
            "mean_pulse_interval_cv_good_only": clean_float(good["pulse_interval_cv"].mean()) if len(good) else None,

            # Review values: include warning rows so we can inspect how much they change the summary.
            "mean_hr_bpm_good_plus_warning": clean_float(good_or_warning["heart_rate_bpm"].mean()) if len(good_or_warning) else None,
            "median_hr_bpm_good_plus_warning": clean_float(good_or_warning["heart_rate_bpm"].median()) if len(good_or_warning) else None,
        }

        rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(["subject_id", "session_id"])


def write_vital_signs_report(
    report_path,
    by_segment_df,
    summary_df,
    by_segment_path,
    summary_path,
    default_fs,
    min_hr_bpm,
    max_hr_bpm,
):
    quality_counts = (
        by_segment_df["quality_flag"]
        .value_counts(dropna=False)
        .rename_axis("quality_flag")
        .reset_index(name="segment_count")
    )

    good_mask = (
        by_segment_df["quality_flag"].eq("good")
        & by_segment_df["heart_rate_bpm"].notna()
    )

    warning_mask = by_segment_df["quality_flag"].eq("warning")
    failed_mask = by_segment_df["quality_flag"].eq("failed")

    good_count = int(good_mask.sum())
    warning_count = int(warning_mask.sum())
    failed_count = int(failed_mask.sum())
    total_count = int(len(by_segment_df))

    mean_hr_good_only = clean_float(by_segment_df.loc[good_mask, "heart_rate_bpm"].mean())
    median_hr_good_only = clean_float(by_segment_df.loc[good_mask, "heart_rate_bpm"].median())

    mean_hr_with_warnings = clean_float(
        by_segment_df.loc[
            by_segment_df["quality_flag"].isin(["good", "warning"])
            & by_segment_df["heart_rate_bpm"].notna(),
            "heart_rate_bpm",
        ].mean()
    )

    lines = []

    lines.append("# Vital signs report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total analyzed segments: {total_count}")
    lines.append(f"- Good vital-sign segments used in strict summary: {good_count}")
    lines.append(f"- Warning segments saved for review: {warning_count}")
    lines.append(f"- Failed segments: {failed_count}")
    lines.append(f"- Mean heart rate from good segments only: {mean_hr_good_only} bpm")
    lines.append(f"- Median heart rate from good segments only: {median_hr_good_only} bpm")
    lines.append(f"- Mean heart rate if warnings are included: {mean_hr_with_warnings} bpm")
    lines.append(f"- Expected heart-rate range used for quality checks: {min_hr_bpm}-{max_hr_bpm} bpm")
    lines.append(f"- Default sampling rate fallback: {default_fs} Hz")
    lines.append("")

    lines.append("## Method")
    lines.append("")
    lines.append(
        "The module estimates vital signs from preprocessed PPG segments. "
        "For each segment it estimates the sampling rate, detects candidate pulse peaks in both signal polarities, "
        "selects the more plausible peak sequence, and computes heart-rate and pulse-interval variability features."
    )
    lines.append("")
    lines.append("Computed values include:")
    lines.append("")
    lines.append("- heart_rate_bpm")
    lines.append("- peak_count")
    lines.append("- mean_pulse_interval_s")
    lines.append("- sdnn_ms")
    lines.append("- rmssd_ms")
    lines.append("- pulse_interval_cv")
    lines.append("- quality_flag")
    lines.append("- quality_reason")
    lines.append("")

    lines.append("## Quality summary")
    lines.append("")
    lines.append(quality_counts.to_markdown(index=False))
    lines.append("")

    lines.append("## Quality policy")
    lines.append("")
    lines.append(
        "Good segments are used for the main heart-rate and pulse-interval summaries. "
        "Warning segments are saved in the segment-level CSV but excluded from the strict summary because they show "
        "irregular pulse intervals or implausible heart-rate estimates. Failed segments are rejected."
    )
    lines.append("")

    lines.append("## Subject/session summary")
    lines.append("")
    if len(summary_df):
        lines.append(summary_df.to_markdown(index=False))
    else:
        lines.append("No subject-level summary could be generated.")
    lines.append("")

    lines.append("## Output files")
    lines.append("")
    lines.append(f"- Segment-level vital signs: `{relative_path(by_segment_path)}`")
    lines.append(f"- Subject/session summary: `{relative_path(summary_path)}`")
    lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "This output adds a physiological interpretation layer to the PPG pipeline. "
        "Instead of only extracting generic statistical features, the pipeline now estimates pulse-derived heart-rate "
        "and pulse-interval variability features for each segment."
    )
    lines.append("")

    lines.append("## Important limitations")
    lines.append("")
    lines.append(
        "These values are signal-derived research estimates, not clinical-grade vital-sign measurements. "
        "The current dataset appears to use short segments and one detected session label, so heart-rate and "
        "pulse-interval variability should be interpreted as baseline PPG-derived features. "
        "Ground-truth ECG or validated beat annotations would be needed for clinical validation."
    )
    lines.append("")

    lines.append("## References used for design")
    lines.append("")
    lines.append("- pyPPG-style workflow: beat detection, fiducial points, and PPG biomarkers.")
    lines.append("- NeuroKit2-style workflow: cleaned PPG, PPG peaks, and PPG rate.")
    lines.append("- PPG beat-detection benchmarking: peak detection quality affects downstream vital-sign estimates.")
    lines.append("")

    report_path.write_text("\n".join(lines))


def extract_vital_signs(
    pipeline_root,
    output_dir=None,
    default_fs=14.0,
    min_hr_bpm=40.0,
    max_hr_bpm=180.0,
):
    pipeline_root = resolve_path(pipeline_root)

    if output_dir is None:
        output_dir = pipeline_root / config.VITAL_SIGNS_DIR_NAME
    else:
        output_dir = resolve_path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    segment_index_df = build_segment_index(pipeline_root)

    rows = []

    for _, feature_row in segment_index_df.iterrows():
        segment_file_value = feature_row.get("segment_file")
        segment_path = find_existing_path(segment_file_value, pipeline_root)

        base_row = {
            "segment_file": safe_string(segment_file_value),
            "subject_id": safe_string(feature_row.get("subject_id")),
            "session_id": safe_string(feature_row.get("session_id")),
            "segment_index": safe_string(feature_row.get("segment_index")),
        }

        if segment_path is None:
            base_row.update(
                {
                    "duration_s": None,
                    "sampling_rate_hz": None,
                    "sampling_rate_source": None,
                    "median_dt_s": None,
                    "selected_peak_polarity": None,
                    "peak_count": None,
                    "peak_prominence_used": None,
                    "heart_rate_bpm": None,
                    "heart_rate_bpm_count": None,
                    "mean_pulse_interval_s": None,
                    "median_pulse_interval_s": None,
                    "pulse_interval_std_s": None,
                    "sdnn_ms": None,
                    "rmssd_ms": None,
                    "pulse_interval_cv": None,
                    "signal_std": None,
                    "signal_range": None,
                    "quality_flag": "failed",
                    "quality_score": 0.0,
                    "quality_reason": "segment file not found",
                }
            )

            rows.append(base_row)
            continue

        try:
            vital_row = estimate_vital_signs_for_segment(
                segment_path,
                default_fs=default_fs,
                min_hr_bpm=min_hr_bpm,
                max_hr_bpm=max_hr_bpm,
            )

            base_row["resolved_segment_file"] = relative_path(segment_path)
            base_row.update(vital_row)

        except Exception as error:
            base_row["resolved_segment_file"] = relative_path(segment_path)
            base_row.update(
                {
                    "duration_s": None,
                    "sampling_rate_hz": None,
                    "sampling_rate_source": None,
                    "median_dt_s": None,
                    "selected_peak_polarity": None,
                    "peak_count": None,
                    "peak_prominence_used": None,
                    "heart_rate_bpm": None,
                    "heart_rate_bpm_count": None,
                    "mean_pulse_interval_s": None,
                    "median_pulse_interval_s": None,
                    "pulse_interval_std_s": None,
                    "sdnn_ms": None,
                    "rmssd_ms": None,
                    "pulse_interval_cv": None,
                    "signal_std": None,
                    "signal_range": None,
                    "quality_flag": "failed",
                    "quality_score": 0.0,
                    "quality_reason": str(error),
                }
            )

        rows.append(base_row)

    by_segment_df = pd.DataFrame(rows)

    by_segment_path = output_dir / config.VITAL_SIGNS_BY_SEGMENT_FILENAME
    summary_path = output_dir / config.VITAL_SIGNS_SUMMARY_BY_SUBJECT_FILENAME
    report_path = output_dir / config.VITAL_SIGNS_REPORT_FILENAME

    summary_df = summarize_by_subject(by_segment_df)

    by_segment_df.to_csv(by_segment_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    write_vital_signs_report(
        report_path=report_path,
        by_segment_df=by_segment_df,
        summary_df=summary_df,
        by_segment_path=by_segment_path,
        summary_path=summary_path,
        default_fs=default_fs,
        min_hr_bpm=min_hr_bpm,
        max_hr_bpm=max_hr_bpm,
    )

    quality_counts = by_segment_df["quality_flag"].value_counts().to_dict()

    good_mask = (
        by_segment_df["quality_flag"].eq("good")
        & by_segment_df["heart_rate_bpm"].notna()
    )

    warning_mask = by_segment_df["quality_flag"].eq("warning")
    failed_mask = by_segment_df["quality_flag"].eq("failed")

    good_segments = int(good_mask.sum())
    warning_segments = int(warning_mask.sum())
    failed_segments = int(failed_mask.sum())

    good_plus_warning_mask = (
        by_segment_df["quality_flag"].isin(["good", "warning"])
        & by_segment_df["heart_rate_bpm"].notna()
    )

    return {
        "success": True,
        "message": "Vital signs extraction completed.",
        "pipeline_root": relative_path(pipeline_root),
        "output_dir": relative_path(output_dir),
        "vital_signs_by_segment_path": relative_path(by_segment_path),
        "vital_signs_summary_by_subject_path": relative_path(summary_path),
        "vital_signs_report_path": relative_path(report_path),
        "total_segments": int(len(by_segment_df)),
        "strict_valid_vital_segments": good_segments,
        "warning_vital_segments": warning_segments,
        "failed_vital_segments": failed_segments,
        "usable_vital_segments": good_segments,
        "quality_counts": quality_counts,
        "mean_hr_bpm_good_only": clean_float(by_segment_df.loc[good_mask, "heart_rate_bpm"].mean()),
        "median_hr_bpm_good_only": clean_float(by_segment_df.loc[good_mask, "heart_rate_bpm"].median()),
        "mean_hr_bpm_good_plus_warning": clean_float(by_segment_df.loc[good_plus_warning_mask, "heart_rate_bpm"].mean()),
        "median_hr_bpm_good_plus_warning": clean_float(by_segment_df.loc[good_plus_warning_mask, "heart_rate_bpm"].median()),
        "default_fs": clean_float(default_fs),
        "min_hr_bpm": clean_float(min_hr_bpm),
        "max_hr_bpm": clean_float(max_hr_bpm),
    }


def main():
    parser = argparse.ArgumentParser(description="Extract PPG-derived vital signs from pipeline segments.")

    parser.add_argument(
        "--pipeline-root",
        required=True,
        help="Pipeline output root containing ppg_segment_features.csv and segment files.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for vital signs files. Defaults to <pipeline-root>/vital_signs.",
    )

    parser.add_argument(
        "--default-fs",
        type=float,
        default=14.0,
        help="Fallback sampling rate in Hz if it cannot be estimated from time column.",
    )

    parser.add_argument(
        "--min-hr-bpm",
        type=float,
        default=40.0,
        help="Minimum plausible heart rate for quality checking.",
    )

    parser.add_argument(
        "--max-hr-bpm",
        type=float,
        default=180.0,
        help="Maximum plausible heart rate for quality checking.",
    )

    args = parser.parse_args()

    result = extract_vital_signs(
        pipeline_root=args.pipeline_root,
        output_dir=args.output_dir,
        default_fs=args.default_fs,
        min_hr_bpm=args.min_hr_bpm,
        max_hr_bpm=args.max_hr_bpm,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
