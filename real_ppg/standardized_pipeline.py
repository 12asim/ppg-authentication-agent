from pathlib import Path
import argparse
import json
import re
import shutil

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent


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


def clean_float(value, digits=6):
    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if pd.isna(value):
        return None

    return round(value, digits)


def estimate_sampling_rate(time_values):
    time_series = pd.to_numeric(pd.Series(time_values), errors="coerce").dropna()

    if len(time_series) < 3:
        return None

    diffs = time_series.diff().dropna()
    diffs = diffs[diffs > 0]

    if len(diffs) == 0:
        return None

    median_dt = float(diffs.median())

    if median_dt <= 0:
        return None

    return 1.0 / median_dt


def parse_preprocessed_filename(path):
    name = Path(path).stem

    match = re.match(
        r"(?P<subject>.+?)_(?P<session>R\d+)_PPG_preprocessed$",
        name,
        re.IGNORECASE,
    )

    if match:
        return {
            "subject_id": str(match.group("subject")),
            "session_id": str(match.group("session")).upper(),
        }

    return {
        "subject_id": name,
        "session_id": "unknown",
    }


def choose_signal_column(df):
    for col in ["normalized_ppg", "filtered_ppg", "detrended_ppg", "clipped_ppg", "raw_ppg", "ppg", "signal"]:
        if col in df.columns:
            return col

    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()

    for col in numeric_columns:
        if col != "time":
            return col

    return None


def segment_preprocessed_files(
    preprocessed_dir,
    output_root,
    window_seconds=10.0,
    overlap_seconds=5.0,
):
    preprocessed_dir = resolve_path(preprocessed_dir)
    output_root = resolve_path(output_root)

    segments_dir = output_root / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(preprocessed_dir.glob("*_preprocessed.csv"))

    if not files:
        return {
            "success": False,
            "message": f"No preprocessed CSV files found in {relative_path(preprocessed_dir)}.",
        }

    rows = []

    for file_path in files:
        info = parse_preprocessed_filename(file_path)

        try:
            df = pd.read_csv(file_path)

            if "time" not in df.columns:
                rows.append(
                    {
                        "success": False,
                        "source_file": relative_path(file_path),
                        "message": "Missing time column.",
                    }
                )
                continue

            signal_column = choose_signal_column(df)

            if signal_column is None:
                rows.append(
                    {
                        "success": False,
                        "source_file": relative_path(file_path),
                        "message": "Could not find usable signal column.",
                    }
                )
                continue

            df["time"] = pd.to_numeric(df["time"], errors="coerce")
            df[signal_column] = pd.to_numeric(df[signal_column], errors="coerce")
            df = df.dropna(subset=["time", signal_column]).sort_values("time")

            fs = estimate_sampling_rate(df["time"])

            if fs is None:
                rows.append(
                    {
                        "success": False,
                        "source_file": relative_path(file_path),
                        "message": "Could not estimate sampling rate.",
                    }
                )
                continue

            min_rows = max(10, int(fs * window_seconds * 0.5))

            start_time = float(df["time"].min())
            max_time = float(df["time"].max())
            step_seconds = window_seconds - overlap_seconds

            segment_index = 0
            current_start = start_time

            while current_start + window_seconds <= max_time + 1e-9:
                current_end = current_start + window_seconds

                segment_df = df[
                    (df["time"] >= current_start)
                    & (df["time"] < current_end)
                ][["time", signal_column]].copy()

                if len(segment_df) >= min_rows:
                    segment_df.columns = ["time", "signal"]

                    output_name = (
                        f"{info['subject_id']}_{info['session_id']}_seg{segment_index:04d}.csv"
                    )
                    output_path = segments_dir / output_name
                    segment_df.to_csv(output_path, index=False)

                    rows.append(
                        {
                            "success": True,
                            "segment_file": relative_path(output_path),
                            "source_file": relative_path(file_path),
                            "subject_id": info["subject_id"],
                            "session_id": info["session_id"],
                            "segment_index": segment_index,
                            "start_time": clean_float(current_start),
                            "end_time": clean_float(current_end),
                            "rows": int(len(segment_df)),
                            "estimated_fs_hz": clean_float(fs),
                            "signal_column": signal_column,
                            "message": "Segment created.",
                        }
                    )

                    segment_index += 1

                current_start += step_seconds

        except Exception as error:
            rows.append(
                {
                    "success": False,
                    "source_file": relative_path(file_path),
                    "message": str(error),
                }
            )

    summary_path = output_root / "segment_summary.csv"
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(summary_path, index=False)

    good_rows = [row for row in rows if row.get("success")]

    return {
        "success": len(good_rows) > 0,
        "message": "Segmentation completed.",
        "preprocessed_dir": relative_path(preprocessed_dir),
        "segments_dir": relative_path(segments_dir),
        "segment_summary_path": relative_path(summary_path),
        "source_file_count": int(len(files)),
        "segment_count": int(len(good_rows)),
    }


def quality_check_segments(output_root):
    output_root = resolve_path(output_root)

    segment_summary_path = output_root / "segment_summary.csv"
    segments_dir = output_root / "segments"
    good_segments_dir = output_root / "good_segments"

    good_segments_dir.mkdir(parents=True, exist_ok=True)

    if not segment_summary_path.exists():
        return {
            "success": False,
            "message": "Missing segment summary. Run segmentation first.",
        }

    segment_summary = pd.read_csv(segment_summary_path)
    segment_summary = segment_summary[segment_summary["success"]]
    rows = []

    for _, row in segment_summary.iterrows():
        segment_path = resolve_path(row["segment_file"])

        try:
            df = pd.read_csv(segment_path)

            signal = pd.to_numeric(df["signal"], errors="coerce").dropna()

            reasons = []

            if len(signal) < 30:
                reasons.append("too_few_rows")

            signal_std = float(signal.std()) if len(signal) else 0.0
            signal_range = float(signal.max() - signal.min()) if len(signal) else 0.0

            if signal_std < 0.005:
                reasons.append("low_std")

            if signal_range < 0.02:
                reasons.append("low_range")

            passed = len(reasons) == 0

            output_file = None

            if passed:
                output_path = good_segments_dir / segment_path.name
                shutil.copy2(segment_path, output_path)
                output_file = relative_path(output_path)

            rows.append(
                {
                    "success": True,
                    "segment_file": relative_path(segment_path),
                    "good_segment_file": output_file,
                    "subject_id": row["subject_id"],
                    "session_id": row["session_id"],
                    "segment_index": row["segment_index"],
                    "pass_quality": passed,
                    "rows": int(len(signal)),
                    "signal_std": clean_float(signal_std),
                    "signal_range": clean_float(signal_range),
                    "reasons": ",".join(reasons) if reasons else "pass",
                }
            )

        except Exception as error:
            rows.append(
                {
                    "success": False,
                    "segment_file": row.get("segment_file"),
                    "good_segment_file": None,
                    "subject_id": row.get("subject_id"),
                    "session_id": row.get("session_id"),
                    "segment_index": row.get("segment_index"),
                    "pass_quality": False,
                    "rows": None,
                    "signal_std": None,
                    "signal_range": None,
                    "reasons": str(error),
                }
            )

    quality_path = output_root / "quality_summary.csv"
    quality_df = pd.DataFrame(rows)
    quality_df.to_csv(quality_path, index=False)

    passed_count = int(quality_df["pass_quality"].sum()) if len(quality_df) else 0

    return {
        "success": passed_count > 0,
        "message": "Quality check completed.",
        "quality_summary_path": relative_path(quality_path),
        "good_segments_dir": relative_path(good_segments_dir),
        "segment_count": int(len(quality_df)),
        "good_segment_count": passed_count,
        "rejected_segment_count": int(len(quality_df) - passed_count),
    }


def compute_features(signal, fs):
    signal = pd.to_numeric(pd.Series(signal), errors="coerce").dropna().to_numpy(dtype=float)

    if len(signal) == 0:
        raise ValueError("Empty signal.")

    peaks, _ = find_peaks(signal, distance=max(1, int(fs * 0.3)))

    q75, q25 = np.percentile(signal, [75, 25])

    duration_seconds = len(signal) / fs if fs and fs > 0 else None

    return {
        "mean": clean_float(np.mean(signal)),
        "std": clean_float(np.std(signal)),
        "min": clean_float(np.min(signal)),
        "max": clean_float(np.max(signal)),
        "range": clean_float(np.max(signal) - np.min(signal)),
        "median": clean_float(np.median(signal)),
        "iqr": clean_float(q75 - q25),
        "rms": clean_float(np.sqrt(np.mean(signal ** 2))),
        "energy": clean_float(np.sum(signal ** 2)),
        "skew": clean_float(pd.Series(signal).skew()),
        "kurtosis": clean_float(pd.Series(signal).kurtosis()),
        "peak_count": int(len(peaks)),
        "peak_rate": clean_float(len(peaks) / duration_seconds) if duration_seconds else None,
        "duration_seconds": clean_float(duration_seconds),
    }


def extract_features(output_root):
    output_root = resolve_path(output_root)

    quality_path = output_root / "quality_summary.csv"

    if not quality_path.exists():
        return {
            "success": False,
            "message": "Missing quality summary. Run quality check first.",
        }

    quality_df = pd.read_csv(quality_path)
    good_df = quality_df[quality_df["pass_quality"]]
    rows = []

    for _, row in good_df.iterrows():
        segment_path = resolve_path(row["good_segment_file"])

        try:
            df = pd.read_csv(segment_path)

            signal = pd.to_numeric(df["signal"], errors="coerce").dropna()
            fs = estimate_sampling_rate(df["time"])

            if fs is None:
                fs = len(signal) / 10.0

            features = compute_features(signal, fs)

            rows.append(
                {
                    "segment_file": row["good_segment_file"],
                    "subject_id": str(row["subject_id"]),
                    "session_id": str(row["session_id"]),
                    "segment_index": int(row["segment_index"]),
                    "estimated_fs_hz": clean_float(fs),
                    **features,
                }
            )

        except Exception as error:
            rows.append(
                {
                    "segment_file": row.get("good_segment_file"),
                    "subject_id": row.get("subject_id"),
                    "session_id": row.get("session_id"),
                    "segment_index": row.get("segment_index"),
                    "error": str(error),
                }
            )

    features_path = output_root / "ppg_segment_features.csv"
    features_df = pd.DataFrame(rows)
    features_df.to_csv(features_path, index=False)

    valid_rows = features_df.dropna(subset=["subject_id"]) if len(features_df) else features_df

    return {
        "success": len(valid_rows) > 0,
        "message": "Feature extraction completed.",
        "features_path": relative_path(features_path),
        "feature_row_count": int(len(valid_rows)),
        "subject_count": int(valid_rows["subject_id"].nunique()) if len(valid_rows) else 0,
    }


def train_models(output_root, test_size=0.20):
    output_root = resolve_path(output_root)

    features_path = output_root / "ppg_segment_features.csv"

    if not features_path.exists():
        return {
            "success": False,
            "message": "Missing feature table. Run feature extraction first.",
        }

    df = pd.read_csv(features_path)
    df["subject_id"] = df["subject_id"].astype(str)

    non_feature_columns = {
        "segment_file",
        "subject_id",
        "session_id",
        "segment_index",
        "error",
        "split",
    }

    feature_columns = [
        col for col in df.columns
        if col not in non_feature_columns
    ]

    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = df["subject_id"]

    valid_mask = X.notna().all(axis=1) & y.notna()
    X = X[valid_mask]
    y = y[valid_mask]
    valid_df = df.loc[valid_mask].copy()

    if len(X) < 10 or y.nunique() < 2:
        return {
            "success": False,
            "message": "Not enough valid feature rows/classes for training.",
        }

    class_counts = y.value_counts()

    if class_counts.min() < 2:
        return {
            "success": False,
            "message": "At least one class has fewer than 2 samples.",
        }

    split_strategy = f"segment_level_random_{int(round((1 - test_size) * 100))}_{int(round(test_size * 100))}"

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    splits_dir = output_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_features_path = splits_dir / "train_features.csv"
    test_features_path = splits_dir / "test_features.csv"
    split_summary_path = splits_dir / "split_summary_by_subject.csv"

    train_features_df = valid_df.loc[X_train.index].copy()
    test_features_df = valid_df.loc[X_test.index].copy()

    train_features_df["split"] = "train"
    test_features_df["split"] = "test"

    train_features_df.to_csv(train_features_path, index=False)
    test_features_df.to_csv(test_features_path, index=False)

    all_subjects = sorted(y.astype(str).unique().tolist())

    train_counts = y_train.astype(str).value_counts()
    test_counts = y_test.astype(str).value_counts()
    total_counts = y.astype(str).value_counts()

    split_summary_df = pd.DataFrame({"subject_id": all_subjects})
    split_summary_df["train_rows"] = split_summary_df["subject_id"].map(train_counts).fillna(0).astype(int)
    split_summary_df["test_rows"] = split_summary_df["subject_id"].map(test_counts).fillna(0).astype(int)
    split_summary_df["total_rows"] = split_summary_df["subject_id"].map(total_counts).fillna(0).astype(int)
    split_summary_df["test_fraction"] = (
        split_summary_df["test_rows"] / split_summary_df["total_rows"].replace(0, np.nan)
    ).round(4)

    split_summary_df.to_csv(split_summary_path, index=False)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42,
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000),
        ),
        "LDA": make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(),
        ),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(),
        ),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=3),
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42,
        ),
    }

    rows = []
    best_name = None
    best_test_accuracy = -1
    best_train_accuracy = None
    best_gap = None
    best_predictions = None
    best_classification_report = None

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)

            train_predictions = model.predict(X_train)
            test_predictions = model.predict(X_test)

            train_accuracy = accuracy_score(y_train, train_predictions)
            test_accuracy_value = accuracy_score(y_test, test_predictions)
            generalization_gap = train_accuracy - test_accuracy_value

            rows.append(
                {
                    "model": name,
                    "accuracy": clean_float(test_accuracy_value),
                    "train_accuracy": clean_float(train_accuracy),
                    "test_accuracy": clean_float(test_accuracy_value),
                    "generalization_gap": clean_float(generalization_gap),
                    "train_rows": int(len(X_train)),
                    "test_rows": int(len(X_test)),
                    "status": "ok",
                    "message": "",
                }
            )

            if test_accuracy_value > best_test_accuracy:
                best_test_accuracy = test_accuracy_value
                best_train_accuracy = train_accuracy
                best_gap = generalization_gap
                best_name = name
                best_predictions = test_predictions
                best_classification_report = classification_report(
                    y_test,
                    test_predictions,
                    zero_division=0,
                )

        except Exception as error:
            rows.append(
                {
                    "model": name,
                    "accuracy": None,
                    "train_accuracy": None,
                    "test_accuracy": None,
                    "generalization_gap": None,
                    "train_rows": int(len(X_train)),
                    "test_rows": int(len(X_test)),
                    "status": "failed",
                    "message": str(error),
                }
            )

    models_dir = output_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_results_path = models_dir / "model_results.csv"
    model_results_df = pd.DataFrame(rows)
    model_results_df.to_csv(model_results_path, index=False)

    confusion_matrix_path = models_dir / "best_model_confusion_matrix.csv"
    predictions_path = models_dir / "best_model_test_predictions.csv"

    report_path = models_dir / "model_report.md"

    lines = []

    lines.append("# Standardized active dataset model report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Feature rows used: {len(X)}")
    lines.append(f"- Subject count: {y.nunique()}")
    lines.append(f"- Best model: {best_name}")
    lines.append(f"- Best train accuracy: {clean_float(best_train_accuracy)}")
    lines.append(f"- Best test accuracy: {clean_float(best_test_accuracy)}")
    lines.append(f"- Best generalization gap: {clean_float(best_gap)}")
    lines.append("")

    lines.append("## Train/test split")
    lines.append("")
    lines.append(f"- Split strategy: {split_strategy}")
    lines.append("- Random state: 42")
    lines.append(f"- Test size: {test_size}")
    lines.append(f"- Train rows: {len(X_train)}")
    lines.append(f"- Test rows: {len(X_test)}")
    lines.append(f"- Training features: `{relative_path(train_features_path)}`")
    lines.append(f"- Testing features: `{relative_path(test_features_path)}`")
    lines.append(f"- Split summary by subject: `{relative_path(split_summary_path)}`")
    lines.append("")

    lines.append("## Split summary by subject")
    lines.append("")
    lines.append(split_summary_df.to_markdown(index=False))
    lines.append("")

    lines.append("## Model comparison")
    lines.append("")

    display_columns = [
        "model",
        "train_accuracy",
        "test_accuracy",
        "generalization_gap",
        "train_rows",
        "test_rows",
        "status",
        "message",
    ]

    display_df = model_results_df[display_columns].copy()
    display_df = display_df.sort_values(
        by=["test_accuracy", "train_accuracy"],
        ascending=[False, False],
        na_position="last",
    )

    lines.append(display_df.to_markdown(index=False))
    lines.append("")

    lines.append("## How to read the train/test gap")
    lines.append("")
    lines.append(
        "The generalization gap is train accuracy minus test accuracy. "
        "A large gap means the model may be memorizing the training segments instead of generalizing well."
    )
    lines.append("")

    if best_predictions is not None:
        labels = sorted(y.astype(str).unique().tolist())

        cm = confusion_matrix(
            y_test.astype(str),
            pd.Series(best_predictions).astype(str),
            labels=labels,
        )

        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        cm_df.index.name = "true_subject"
        cm_df.to_csv(confusion_matrix_path)

        prediction_columns = [
            col for col in ["segment_file", "subject_id", "session_id", "segment_index"]
            if col in valid_df.columns
        ]

        prediction_df = valid_df.loc[X_test.index, prediction_columns].copy()
        prediction_df["predicted_subject_id"] = pd.Series(best_predictions, index=X_test.index).astype(str)
        prediction_df["correct"] = (
            prediction_df["subject_id"].astype(str)
            == prediction_df["predicted_subject_id"].astype(str)
        )

        prediction_df.to_csv(predictions_path, index=False)

        lines.append("## Best model confusion matrix")
        lines.append("")
        lines.append(f"Saved CSV: `{relative_path(confusion_matrix_path)}`")
        lines.append("")
        lines.append(cm_df.to_markdown())
        lines.append("")

        lines.append("## Best model test predictions")
        lines.append("")
        lines.append(f"Saved CSV: `{relative_path(predictions_path)}`")
        lines.append("")

        lines.append("## Classification report")
        lines.append("")
        lines.append("```text")
        lines.append(best_classification_report)
        lines.append("```")
        lines.append("")

    lines.append("## Meeting-ready interpretation")
    lines.append("")
    lines.append(
        "The pipeline now uses an explicit held-out train/test split and reports both train and test accuracy. "
        "This makes the baseline evaluation clearer than reporting one accuracy number alone."
    )
    lines.append("")

    lines.append("## Important limitation")
    lines.append("")
    lines.append(
        "This is still a segment-level split. If segments from the same recording appear in both train and test sets, "
        "the result can be optimistic. Because only one session label is currently detected, this should be presented "
        "as a clear baseline evaluation, not a final cross-session biometric validation."
    )
    lines.append("")

    report_path.write_text(chr(10).join(lines))

    return {
        "success": best_name is not None,
        "message": "Model training completed.",
        "model_results_path": relative_path(model_results_path),
        "model_report_path": relative_path(report_path),
        "confusion_matrix_path": relative_path(confusion_matrix_path) if best_predictions is not None else None,
        "best_model_predictions_path": relative_path(predictions_path) if best_predictions is not None else None,
        "train_features_path": relative_path(train_features_path),
        "test_features_path": relative_path(test_features_path),
        "split_summary_path": relative_path(split_summary_path),
        "model_count": int(len(models)),
        "best_model": best_name,
        "best_accuracy": clean_float(best_test_accuracy),
        "best_train_accuracy": clean_float(best_train_accuracy),
        "best_test_accuracy": clean_float(best_test_accuracy),
        "best_generalization_gap": clean_float(best_gap),
        "split_strategy": split_strategy,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_row_count": int(len(X)),
        "subject_count": int(y.nunique()),
    }

def run_full_standardized_pipeline(preprocessed_dir, output_root):
    segment_result = segment_preprocessed_files(
        preprocessed_dir=preprocessed_dir,
        output_root=output_root,
    )

    if not segment_result.get("success"):
        return segment_result

    quality_result = quality_check_segments(output_root=output_root)

    if not quality_result.get("success"):
        return quality_result

    feature_result = extract_features(output_root=output_root)

    if not feature_result.get("success"):
        return feature_result

    model_result = train_models(output_root=output_root)

    return {
        "success": model_result.get("success"),
        "message": "Standardized pipeline completed.",
        "output_root": relative_path(resolve_path(output_root)),
        "segments_dir": segment_result.get("segments_dir"),
        "segment_count": segment_result.get("segment_count"),
        "good_segment_count": quality_result.get("good_segment_count"),
        "rejected_segment_count": quality_result.get("rejected_segment_count"),
        "features_path": feature_result.get("features_path"),
        "feature_row_count": feature_result.get("feature_row_count"),
        "train_features_path": model_result.get("train_features_path"),
        "test_features_path": model_result.get("test_features_path"),
        "split_strategy": model_result.get("split_strategy"),
        "model_results_path": model_result.get("model_results_path"),
        "model_report_path": model_result.get("model_report_path"),
        "model_count": model_result.get("model_count"),
        "best_model": model_result.get("best_model"),
        "best_accuracy": model_result.get("best_accuracy"),
        "subject_count": model_result.get("subject_count"),
        "split_strategy": model_result.get("split_strategy"),
        "train_rows": model_result.get("train_rows"),
        "test_rows": model_result.get("test_rows"),
        "train_features_path": model_result.get("train_features_path"),
        "test_features_path": model_result.get("test_features_path"),
        "split_summary_path": model_result.get("split_summary_path"),
        "confusion_matrix_path": model_result.get("confusion_matrix_path"),
        "best_model_predictions_path": model_result.get("best_model_predictions_path"),
        "best_train_accuracy": model_result.get("best_train_accuracy"),
        "best_test_accuracy": model_result.get("best_test_accuracy"),
        "best_generalization_gap": model_result.get("best_generalization_gap"),
    }


def print_json(data):
    print(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Run standardized PPG pipeline steps.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    full_parser = subparsers.add_parser("full")
    full_parser.add_argument("--preprocessed-dir", required=True)
    full_parser.add_argument("--output-root", required=True)

    segment_parser = subparsers.add_parser("segment")
    segment_parser.add_argument("--preprocessed-dir", required=True)
    segment_parser.add_argument("--output-root", required=True)

    quality_parser = subparsers.add_parser("quality")
    quality_parser.add_argument("--output-root", required=True)

    features_parser = subparsers.add_parser("features")
    features_parser.add_argument("--output-root", required=True)

    models_parser = subparsers.add_parser("models")
    models_parser.add_argument("--output-root", required=True)

    args = parser.parse_args()

    if args.command == "full":
        print_json(
            run_full_standardized_pipeline(
                preprocessed_dir=args.preprocessed_dir,
                output_root=args.output_root,
            )
        )

    elif args.command == "segment":
        print_json(
            segment_preprocessed_files(
                preprocessed_dir=args.preprocessed_dir,
                output_root=args.output_root,
            )
        )

    elif args.command == "quality":
        print_json(quality_check_segments(output_root=args.output_root))

    elif args.command == "features":
        print_json(extract_features(output_root=args.output_root))

    elif args.command == "models":
        print_json(train_models(output_root=args.output_root))


if __name__ == "__main__":
    main()
