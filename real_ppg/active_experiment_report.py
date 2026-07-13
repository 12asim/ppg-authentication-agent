from pathlib import Path
import argparse
import json
import re

import pandas as pd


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


def read_csv_if_exists(path):
    path = resolve_path(path)

    if not path.exists():
        return None

    return pd.read_csv(path)


def bool_count(df, column, value=True):
    if df is None or column not in df.columns:
        return None

    return int((df[column] == value).sum())


def safe_len(df):
    if df is None:
        return 0

    return int(len(df))


def safe_nunique(df, column):
    if df is None or column not in df.columns:
        return 0

    return int(df[column].dropna().astype(str).nunique())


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



def read_model_report_value(model_report_path, label):
    model_report_path = resolve_path(model_report_path)

    if not model_report_path.exists():
        return None

    text = model_report_path.read_text()

    pattern = rf"^- {re.escape(label)}:\s*(.+)$"

    for line in text.splitlines():
        match = re.match(pattern, line.strip())
        if match:
            value = match.group(1).strip()
            if value and value.lower() not in {"none", "null", "not available"}:
                return value

    return None


def get_best_model(model_results_df):
    """Return the best model from either old 80/20 or newer 60/20/20 result tables."""
    if model_results_df is None or model_results_df.empty:
        return None, None

    ok_df = model_results_df.copy()

    if "status" in ok_df.columns:
        ok_df = ok_df[ok_df["status"].astype(str).str.lower() == "ok"]

    if ok_df.empty:
        return None, None

    if "test_accuracy" in ok_df.columns:
        ok_df["test_accuracy"] = pd.to_numeric(ok_df["test_accuracy"], errors="coerce")
        ok_df = ok_df.dropna(subset=["test_accuracy"])
        if ok_df.empty:
            return None, None
        best_row = ok_df.sort_values("test_accuracy", ascending=False).iloc[0]
        return str(best_row["model"]), clean_float(best_row["test_accuracy"], digits=6)

    if "accuracy" in ok_df.columns:
        ok_df["accuracy"] = pd.to_numeric(ok_df["accuracy"], errors="coerce")
        ok_df = ok_df.dropna(subset=["accuracy"])
        if ok_df.empty:
            return None, None
        best_row = ok_df.sort_values("accuracy", ascending=False).iloc[0]
        return str(best_row["model"]), clean_float(best_row["accuracy"], digits=6)

    return None, None


def generate_active_experiment_report(
    pipeline_root,
    preprocess_dir,
    output_path=None,
):
    pipeline_root = resolve_path(pipeline_root)
    preprocess_dir = resolve_path(preprocess_dir)

    preprocess_summary_path = preprocess_dir / "preprocessing_summary.csv"
    segment_summary_path = pipeline_root / "segment_summary.csv"
    quality_summary_path = pipeline_root / "quality_summary.csv"
    features_path = pipeline_root / "ppg_segment_features.csv"
    # Prefer the professor-style 60/20/20 training pipeline results when available.
    # pipeline_root is: outputs_private/active_runs/<dataset>/pipeline
    active_run_dir = pipeline_root.parent
    train_pipeline_model_results_path = active_run_dir / "train_pipeline" / "model_results.csv"
    old_pipeline_model_results_path = pipeline_root / "models" / "model_results.csv"

    if train_pipeline_model_results_path.exists():
        model_results_path = train_pipeline_model_results_path
        model_result_source = "train_pipeline_60_20_20"
    else:
        model_results_path = old_pipeline_model_results_path
        model_result_source = "standardized_pipeline_80_20"
    model_report_path = pipeline_root / "models" / "model_report.md"

    preprocess_df = read_csv_if_exists(preprocess_summary_path)
    segment_df = read_csv_if_exists(segment_summary_path)
    quality_df = read_csv_if_exists(quality_summary_path)
    features_df = read_csv_if_exists(features_path)
    model_results_df = read_csv_if_exists(model_results_path)

    best_model, best_accuracy = get_best_model(model_results_df)

    split_strategy = read_model_report_value(model_report_path, "Split strategy")
    train_rows = None
    test_rows = None

    if model_results_df is not None and len(model_results_df) > 0:
        first_model_row = model_results_df.iloc[0]

        split_strategy = first_model_row.get("split_strategy")

        if "train_rows" in model_results_df.columns and pd.notna(first_model_row.get("train_rows")):
            train_rows = int(first_model_row.get("train_rows"))

        if "test_rows" in model_results_df.columns and pd.notna(first_model_row.get("test_rows")):
            test_rows = int(first_model_row.get("test_rows"))

    train_features_path = pipeline_root / "splits" / "train_features.csv"
    test_features_path = pipeline_root / "splits" / "test_features.csv"

    processed_files = bool_count(preprocess_df, "success", True)
    failed_preprocess_files = bool_count(preprocess_df, "success", False)

    segment_count = bool_count(segment_df, "success", True)

    if segment_count is None:
        segment_count = safe_len(segment_df)

    good_segment_count = bool_count(quality_df, "pass_quality", True)
    rejected_segment_count = bool_count(quality_df, "pass_quality", False)

    feature_row_count = safe_len(features_df)
    subject_count = safe_nunique(features_df, "subject_id")
    session_count = safe_nunique(features_df, "session_id")

    session_ids = []

    if features_df is not None and "session_id" in features_df.columns:
        session_ids = sorted(features_df["session_id"].dropna().astype(str).unique().tolist())

    if split_strategy is None:
        train_rows_value = locals().get("train_rows")
        test_rows_value = locals().get("test_rows")

        if train_rows_value is not None and test_rows_value is not None:
            total_split_rows = train_rows_value + test_rows_value

            if total_split_rows > 0:
                train_percent = int(round((train_rows_value / total_split_rows) * 100))
                test_percent = 100 - train_percent
                split_strategy = f"segment_level_random_{train_percent}_{test_percent}"

    if output_path is None:
        output_path = pipeline_root / "active_dataset_experiment_report.md"
    else:
        output_path = resolve_path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []

    lines.append("# Active dataset experiment report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Pipeline output folder: `{relative_path(pipeline_root)}`")
    lines.append(f"- Preprocessing output folder: `{relative_path(preprocess_dir)}`")
    lines.append(f"- Processed files: {processed_files}")
    lines.append(f"- Failed preprocessing files: {failed_preprocess_files}")
    lines.append(f"- Segments created: {segment_count}")
    lines.append(f"- Good segments: {good_segment_count}")
    lines.append(f"- Rejected segments: {rejected_segment_count}")
    lines.append(f"- Feature rows: {feature_row_count}")
    lines.append(f"- Subjects: {subject_count}")
    lines.append(f"- Sessions detected: {session_count}")
    lines.append(f"- Session IDs: {', '.join(session_ids) if session_ids else 'not available'}")
    lines.append("")
    lines.append("## Model results")
    lines.append("")
    lines.append(f"- Best model: {best_model}")
    lines.append(f"- Best accuracy: {best_accuracy}")
    lines.append("")
    lines.append("## Train/test split")
    lines.append("")
    lines.append(f"- Split strategy: {split_strategy if split_strategy else 'not available'}")
    lines.append(f"- Train rows: {train_rows if train_rows is not None else 'not available'}")
    lines.append(f"- Test rows: {test_rows if test_rows is not None else 'not available'}")
    lines.append(f"- Training features: `{relative_path(train_features_path)}`")
    lines.append(f"- Testing features: `{relative_path(test_features_path)}`")
    lines.append("")
    lines.append(
        "The model is trained on the training feature table and evaluated on the testing feature table. "
        "This makes the training/testing setup explicit, although the current split is still segment-level."
    )
    lines.append("")

    if model_results_df is not None:
        lines.append("### Model comparison")
        lines.append("")
        lines.append(model_results_df.to_markdown(index=False))
        lines.append("")

    lines.append("## Output files")
    lines.append("")
    lines.append(f"- Preprocessing summary: `{relative_path(preprocess_summary_path)}`")
    lines.append(f"- Segment summary: `{relative_path(segment_summary_path)}`")
    lines.append(f"- Quality summary: `{relative_path(quality_summary_path)}`")
    lines.append(f"- Feature table: `{relative_path(features_path)}`")
    lines.append(f"- Model results: `{relative_path(model_results_path)}`")
    lines.append(f"- Model report: `{relative_path(model_report_path)}`")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "This run shows that the active dataset can move through the full workflow: "
        "standardization, preprocessing, segmentation, quality checking, feature extraction, "
        "and baseline model training."
    )
    lines.append("")
    lines.append("## Important limitation")
    lines.append("")
    lines.append(
        "The current result should be treated as a pipeline sanity check. "
        "The dataset appears to use one session label, so segment-level train/test results may be too optimistic. "
        "A stronger biometric authentication claim would need a more careful evaluation protocol, ideally with separate sessions or a subject/session split."
    )
    lines.append("")

    output_path.write_text("\n".join(lines))

    return {
        "success": True,
        "message": "Active dataset experiment report generated.",
        "report_path": relative_path(output_path),
        "pipeline_root": relative_path(pipeline_root),
        "preprocess_dir": relative_path(preprocess_dir),
        "processed_files": processed_files,
        "failed_preprocess_files": failed_preprocess_files,
        "segment_count": segment_count,
        "good_segment_count": good_segment_count,
        "rejected_segment_count": rejected_segment_count,
        "feature_row_count": feature_row_count,
        "subject_count": subject_count,
        "session_count": session_count,
        "session_ids": session_ids,
        "best_model": best_model,
        "best_accuracy": best_accuracy,
        "split_strategy": split_strategy,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_features_path": relative_path(train_features_path),
        "test_features_path": relative_path(test_features_path),
    }


def print_json(data):
    print(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Generate active dataset experiment report.")

    parser.add_argument(
        "--pipeline-root",
        default="outputs_private/active_runs/active_dataset/pipeline",
    )

    parser.add_argument(
        "--preprocess-dir",
        default="outputs_private/active_runs/active_dataset/preprocessed",
    )

    parser.add_argument(
        "--output-path",
        default=None,
    )

    args = parser.parse_args()

    print_json(
        generate_active_experiment_report(
            pipeline_root=args.pipeline_root,
            preprocess_dir=args.preprocess_dir,
            output_path=args.output_path,
        )
    )


if __name__ == "__main__":
    main()
