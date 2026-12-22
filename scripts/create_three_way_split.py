from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

try:
    from real_ppg import config
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from real_ppg import config


def find_feature_file(pipeline_root):
    pipeline_root = Path(pipeline_root)

    candidates = []
    for pattern in [
        f"**/{config.PPG_SEGMENT_FEATURES_FILENAME}",
        "**/*segment_features*.csv",
        "**/*features*.csv",
    ]:
        candidates.extend(pipeline_root.glob(pattern))

    clean = []
    for path in candidates:
        lower = str(path).lower()
        if "/splits/" in lower:
            continue
        if config.TRAIN_FEATURES_FILENAME.removesuffix(".csv") in lower or config.TEST_FEATURES_FILENAME.removesuffix(".csv") in lower or config.VALIDATION_FEATURES_FILENAME.removesuffix(".csv") in lower:
            continue
        if path.is_file():
            clean.append(path)

    clean = sorted(set(clean))

    if not clean:
        raise FileNotFoundError(f"No feature CSV found under {pipeline_root}")

    for path in clean:
        if path.name == config.PPG_SEGMENT_FEATURES_FILENAME:
            return path

    return clean[0]


def session_sort_key(value):
    text = str(value)
    match = re.search(r"(\d+)", text)
    if match:
        return int(match.group(1))
    return text


def split_rows_grouped(df, seed):
    train_parts = []
    test_parts = []
    validation_parts = []
    summary_rows = []

    if "subject_id" not in df.columns:
        raise ValueError("Feature file must contain subject_id.")

    recording_columns = ["subject_id"]
    if "session_id" in df.columns:
        recording_columns.append("session_id")

    for recording_key, recording_df in df.groupby(recording_columns, sort=True):
        sort_columns = [
            column
            for column in ["segment_index", "start_time"]
            if column in recording_df.columns
        ]
        if sort_columns:
            recording_df = recording_df.sort_values(sort_columns, kind="stable")

        n = len(recording_df)
        validation_rows = int(round(n * config.VALIDATION_RATIO))
        validation_start = n - validation_rows
        train_end = min(int(round(validation_start * 0.65)), max(0, validation_start - 1))
        gap_index = min(train_end, validation_start)
        test_start = min(gap_index + 1, validation_start)

        train_df = recording_df.iloc[:train_end].copy()
        test_df = recording_df.iloc[test_start:validation_start].copy()
        validation_df = recording_df.iloc[validation_start:].copy()

        train_parts.append(train_df)
        test_parts.append(test_df)
        validation_parts.append(validation_df)

        if isinstance(recording_key, tuple):
            subject_id, session_id = recording_key
        else:
            subject_id, session_id = recording_key, None

        summary_rows.append(
            {
                "subject_id": subject_id,
                "session_id": session_id,
                "split_method": "sequential_by_recording_with_one_segment_gap",
                "total_rows": n,
                "train_rows": len(train_df),
                "skipped_rows": int(gap_index < n),
                "test_rows": len(test_df),
                "validation_rows": len(validation_df),
            }
        )

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        pd.concat(validation_parts, ignore_index=True),
        pd.DataFrame(summary_rows),
        "sequential_by_recording_with_one_segment_gap",
    )


def split_sessions_grouped(df, seed):
    return split_rows_grouped(df, seed)


def split_rows_randomly(df, seed):
    train_parts = []
    test_parts = []
    validation_parts = []
    summary_rows = []

    if "subject_id" not in df.columns:
        raise ValueError("Feature file must contain subject_id.")

    for subject_id, subject_df in df.groupby("subject_id", sort=True):
        subject_df = subject_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(subject_df)
        train_end = int(round(n * config.TRAIN_RATIO))
        test_end = train_end + int(round(n * config.TEST_RATIO))

        if n >= 3:
            train_end = max(1, min(train_end, n - 2))
            test_end = max(train_end + 1, min(test_end, n - 1))

        train_df = subject_df.iloc[:train_end].copy()
        test_df = subject_df.iloc[train_end:test_end].copy()
        validation_df = subject_df.iloc[test_end:].copy()
        train_parts.append(train_df)
        test_parts.append(test_df)
        validation_parts.append(validation_df)
        summary_rows.append(
            {
                "subject_id": subject_id,
                "split_method": "random_grouped_by_subject",
                "total_rows": n,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "validation_rows": len(validation_df),
            }
        )

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        pd.concat(validation_parts, ignore_index=True),
        pd.DataFrame(summary_rows),
        "random_grouped_by_subject",
    )


def split_subjects_grouped(df):
    if "subject_id" not in df.columns:
        raise ValueError("Feature file must contain subject_id.")

    subjects = sorted(df["subject_id"].dropna().unique(), key=session_sort_key)
    n = len(subjects)
    train_end = int(round(n * config.TRAIN_RATIO))
    test_end = train_end + int(round(n * config.TEST_RATIO))

    if n >= 3:
        train_end = max(1, min(train_end, n - 2))
        test_end = max(train_end + 1, min(test_end, n - 1))

    train_subjects = subjects[:train_end]
    test_subjects = subjects[train_end:test_end]
    validation_subjects = subjects[test_end:]

    train_df = df[df["subject_id"].isin(train_subjects)].copy()
    test_df = df[df["subject_id"].isin(test_subjects)].copy()
    validation_df = df[df["subject_id"].isin(validation_subjects)].copy()

    assignments = {
        subject_id: split_name
        for split_name, split_subjects in [
            ("train", train_subjects),
            ("test", test_subjects),
            ("validation", validation_subjects),
        ]
        for subject_id in split_subjects
    }
    summary_df = pd.DataFrame(
        {
            "subject_id": subjects,
            "split_method": "subject_wise_stable_order",
            "assigned_split": [assignments[subject_id] for subject_id in subjects],
            "total_rows": [
                int((df["subject_id"] == subject_id).sum())
                for subject_id in subjects
            ],
        }
    )

    return (
        train_df,
        test_df,
        validation_df,
        summary_df,
        "subject_wise_stable_order",
    )


def create_three_way_split(pipeline_root, output_root, mode, seed):
    pipeline_root = Path(pipeline_root)
    output_root = Path(output_root)

    feature_path = find_feature_file(pipeline_root)
    df = pd.read_csv(feature_path)

    if mode == "auto":
        if "session_id" in df.columns:
            session_counts = df.groupby("subject_id")["session_id"].nunique()
            if len(session_counts) and session_counts.min() >= 3:
                mode_to_use = "session"
            else:
                mode_to_use = "row"
        else:
            mode_to_use = "row"
    else:
        mode_to_use = mode

    if mode_to_use in {"auto", "session", "row", "sequential"}:
        train_df, test_df, validation_df, summary_df, split_method = split_rows_grouped(df, seed)
    elif mode_to_use == "random":
        train_df, test_df, validation_df, summary_df, split_method = split_rows_randomly(df, seed)
    elif mode_to_use == "subject":
        train_df, test_df, validation_df, summary_df, split_method = split_subjects_grouped(df)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    empty_splits = [
        name
        for name, split_df in [
            ("train", train_df),
            ("test", test_df),
            ("validation", validation_df),
        ]
        if split_df.empty
    ]
    if empty_splits:
        if mode_to_use == "subject":
            hint = "Subject mode needs at least 3 subjects."
        elif mode_to_use == "random":
            hint = "Random mode needs at least 3 good segments per subject."
        else:
            hint = (
                "Recordings are probably too short. Each one needs at least "
                "6 good segments, so a bit over a minute of clean signal."
            )

        result = {
            "success": False,
            "message": f"Not enough data to split. Nothing left for: {', '.join(empty_splits)}. {hint}",
            "split_method": split_method,
            "total_rows": len(df),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "validation_rows": len(validation_df),
        }
        print(json.dumps(result, indent=2))
        return result

    splits_dir = output_root / config.SPLITS_DIR_NAME
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_path = splits_dir / config.TRAIN_FEATURES_FILENAME
    test_path = splits_dir / config.TEST_FEATURES_FILENAME
    validation_path = splits_dir / config.VALIDATION_FEATURES_FILENAME
    summary_path = splits_dir / config.SPLIT_SUMMARY_BY_SUBJECT_FILENAME
    report_path = output_root / config.THREE_WAY_SPLIT_REPORT_FILENAME

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    validation_df.to_csv(validation_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    total_rows = len(df)
    skipped_rows = total_rows - len(train_df) - len(test_df) - len(validation_df)
    seed_note = (
        f"`{seed}`"
        if split_method == "random_grouped_by_subject"
        else "not used by this deterministic split"
    )

    report = f"""# Three-way split report

## Summary

- Source feature file: `{feature_path}`
- Split method: `{split_method}`
- Random seed: {seed_note}
- Total rows: {total_rows}
- Train rows: {len(train_df)}
- Skipped rows: {skipped_rows}
- Test rows: {len(test_df)}
- Validation rows: {len(validation_df)}
- Train percent: {len(train_df) / total_rows:.3f}
- Test percent: {len(test_df) / total_rows:.3f}
- Validation percent: {len(validation_df) / total_rows:.3f}

## Purpose

The training pipeline should use the train split to fit models and the test split to compare models.

The validation split should stay untouched until the separate validation pipeline runs.

## Output files

- Train features: `{train_path}`
- Test features: `{test_path}`
- Validation features: `{validation_path}`
- Split summary: `{summary_path}`
"""

    report_path.write_text(report)

    result = {
        "success": True,
        "feature_path": str(feature_path),
        "output_root": str(output_root),
        "split_method": split_method,
        "total_rows": total_rows,
        "train_rows": len(train_df),
        "skipped_rows": skipped_rows,
        "test_rows": len(test_df),
        "validation_rows": len(validation_df),
        "train_percent": round(len(train_df) / total_rows, 4),
        "test_percent": round(len(test_df) / total_rows, 4),
        "validation_percent": round(len(validation_df) / total_rows, 4),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "validation_path": str(validation_path),
        "report_path": str(report_path),
    }

    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="Create 60/20/20 train/test/validation feature splits.")
    parser.add_argument("--pipeline-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--mode",
        choices=["auto", "session", "row", "random", "sequential", "subject"],
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    result = create_three_way_split(
        pipeline_root=args.pipeline_root,
        output_root=args.output_root,
        mode=args.mode,
        seed=args.seed,
    )

    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
