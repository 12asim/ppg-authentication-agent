from pathlib import Path
import argparse
import re
import shutil

import pandas as pd


def session_sort_key(session_value):
    text = str(session_value)

    match = re.search(r"(\d+)", text)

    if match:
        return int(match.group(1))

    return text


def find_feature_file(pipeline_root):
    pipeline_root = Path(pipeline_root)

    candidates = []

    for pattern in [
        "**/ppg_segment_features.csv",
        "**/*segment_features*.csv",
        "**/*features*.csv",
    ]:
        candidates.extend(pipeline_root.glob(pattern))

    clean_candidates = []

    for path in candidates:
        lower = str(path).lower()

        if "/splits/" in lower:
            continue

        if "train_features" in lower or "test_features" in lower:
            continue

        if path.is_file():
            clean_candidates.append(path)

    clean_candidates = sorted(set(clean_candidates))

    if not clean_candidates:
        raise FileNotFoundError(f"Could not find feature CSV inside {pipeline_root}")

    # Prefer exact common name.
    for path in clean_candidates:
        if path.name == "ppg_segment_features.csv":
            return path

    return clean_candidates[0]


def create_cross_session_split(pipeline_root, output_root):
    pipeline_root = Path(pipeline_root)
    output_root = Path(output_root)

    feature_path = find_feature_file(pipeline_root)

    df = pd.read_csv(feature_path)

    required = {"subject_id", "session_id"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Feature file is missing required columns: {sorted(missing)}")

    if output_root.exists():
        shutil.rmtree(output_root)

    features_out_dir = output_root / "features"
    splits_out_dir = output_root / "splits"

    features_out_dir.mkdir(parents=True, exist_ok=True)
    splits_out_dir.mkdir(parents=True, exist_ok=True)

    copied_feature_path = features_out_dir / feature_path.name
    shutil.copy2(feature_path, copied_feature_path)

    train_parts = []
    test_parts = []
    summary_rows = []

    for subject_id, subject_df in df.groupby("subject_id"):
        sessions = sorted(subject_df["session_id"].dropna().unique(), key=session_sort_key)

        if len(sessions) < 2:
            # Cannot do cross-session for this subject.
            # Put everything in train and mark no test.
            train_df = subject_df.copy()
            test_df = subject_df.iloc[0:0].copy()

            train_sessions = sessions
            test_sessions = []

        else:
            # Hold out the latest session for this subject.
            test_session = sessions[-1]
            train_sessions = sessions[:-1]
            test_sessions = [test_session]

            train_df = subject_df[subject_df["session_id"].isin(train_sessions)].copy()
            test_df = subject_df[subject_df["session_id"].isin(test_sessions)].copy()

        train_parts.append(train_df)
        test_parts.append(test_df)

        summary_rows.append(
            {
                "subject_id": subject_id,
                "available_sessions": ",".join(map(str, sessions)),
                "train_sessions": ",".join(map(str, train_sessions)),
                "test_sessions": ",".join(map(str, test_sessions)),
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "split_type": "cross_session_holdout_last_session",
            }
        )

    train_features = pd.concat(train_parts, ignore_index=True)
    test_features = pd.concat(test_parts, ignore_index=True)

    summary_df = pd.DataFrame(summary_rows)

    train_path = splits_out_dir / "train_features.csv"
    test_path = splits_out_dir / "test_features.csv"
    summary_path = splits_out_dir / "split_summary_by_subject.csv"
    report_path = output_root / "cross_session_split_report.md"

    train_features.to_csv(train_path, index=False)
    test_features.to_csv(test_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    train_subjects = train_features["subject_id"].nunique()
    test_subjects = test_features["subject_id"].nunique()
    train_sessions = train_features["session_id"].nunique()
    test_sessions = test_features["session_id"].nunique()

    overlapping_subject_sessions = pd.merge(
        train_features[["subject_id", "session_id"]].drop_duplicates(),
        test_features[["subject_id", "session_id"]].drop_duplicates(),
        on=["subject_id", "session_id"],
        how="inner",
    )

    report = f"""# Cross-session split report

## Summary

- Source feature file: `{feature_path}`
- Output root: `{output_root}`
- Split strategy: `cross_session_holdout_last_session`
- Train rows: {len(train_features)}
- Test rows: {len(test_features)}
- Train subjects: {train_subjects}
- Test subjects: {test_subjects}
- Train session labels: {train_sessions}
- Test session labels: {test_sessions}
- Subject-session overlap between train and test: {len(overlapping_subject_sessions)}

## Interpretation

This split trains on earlier sessions for each subject and tests on a held-out later session.

This is stronger than random segment-level splitting because the model cannot test on segments from the exact same recording session used for training.

## Important limitation

Session labels are inferred from the Seeing Red video index after conversion. This is a cross-recording/session split, but it still depends on the dataset's original collection design.

## Output files

- Train features: `{train_path}`
- Test features: `{test_path}`
- Split summary: `{summary_path}`
"""

    report_path.write_text(report)

    print("Cross-session split created.")
    print(f"feature_path: {feature_path}")
    print(f"output_root: {output_root}")
    print(f"train_rows: {len(train_features)}")
    print(f"test_rows: {len(test_features)}")
    print(f"train_subjects: {train_subjects}")
    print(f"test_subjects: {test_subjects}")
    print(f"subject_session_overlap: {len(overlapping_subject_sessions)}")
    print(f"report_path: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Create cross-session train/test split from PPG segment features.")

    parser.add_argument("--pipeline-root", required=True)
    parser.add_argument("--output-root", required=True)

    args = parser.parse_args()

    create_cross_session_split(
        pipeline_root=args.pipeline_root,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()
