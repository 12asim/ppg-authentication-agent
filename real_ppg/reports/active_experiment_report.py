from pathlib import Path
import argparse
import json

import pandas as pd

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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



def get_best_model(model_results_df):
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


def read_json_if_exists(path):
    path = resolve_path(path)

    if not path.exists():
        return None

    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def get_validation_accuracy(validation_predictions_df):
    if validation_predictions_df is None or validation_predictions_df.empty:
        return None

    if "prediction_correct" not in validation_predictions_df.columns:
        return None

    correct = validation_predictions_df["prediction_correct"]

    if correct.dtype != bool:
        correct = correct.astype(str).str.lower().isin({"true", "1", "yes"})

    return clean_float(correct.mean(), digits=6)


def generate_active_experiment_report(
    pipeline_root,
    preprocess_dir,
    output_path=None,
):
    pipeline_root = resolve_path(pipeline_root)
    preprocess_dir = resolve_path(preprocess_dir)

    preprocess_summary_path = preprocess_dir / config.PREPROCESSING_SUMMARY_FILENAME
    segment_summary_path = pipeline_root / config.SEGMENT_SUMMARY_FILENAME
    quality_summary_path = pipeline_root / config.QUALITY_SUMMARY_FILENAME
    features_path = pipeline_root / config.PPG_SEGMENT_FEATURES_FILENAME

    # pipeline_root is: outputs_private/active_runs/<dataset>/pipeline
    active_run_dir = pipeline_root.parent
    split_root = active_run_dir / config.THREE_WAY_SPLIT_DIR_NAME
    train_pipeline_dir = active_run_dir / config.TRAIN_PIPELINE_DIR_NAME
    validation_pipeline_dir = active_run_dir / config.VALIDATION_PIPELINE_DIR_NAME

    model_results_path = train_pipeline_dir / config.MODEL_RESULTS_FILENAME
    train_report_path = train_pipeline_dir / config.TRAIN_PIPELINE_REPORT_FILENAME
    feature_schema_path = train_pipeline_dir / config.FEATURE_SCHEMA_FILENAME
    best_model_path = train_pipeline_dir / config.BEST_MODEL_FILENAME
    validation_predictions_path = validation_pipeline_dir / "validation_predictions.csv"
    validation_report_path = validation_pipeline_dir / config.VALIDATION_PIPELINE_REPORT_FILENAME

    preprocess_df = read_csv_if_exists(preprocess_summary_path)
    segment_df = read_csv_if_exists(segment_summary_path)
    quality_df = read_csv_if_exists(quality_summary_path)
    features_df = read_csv_if_exists(features_path)
    model_results_df = read_csv_if_exists(model_results_path)
    validation_predictions_df = read_csv_if_exists(validation_predictions_path)
    feature_schema = read_json_if_exists(feature_schema_path) or {}

    best_model, best_accuracy = get_best_model(model_results_df)
    validation_accuracy = get_validation_accuracy(validation_predictions_df)

    train_rows = feature_schema.get("train_rows")
    test_rows = feature_schema.get("test_rows")
    validation_rows = safe_len(validation_predictions_df) if validation_predictions_df is not None else None

    train_features_path = split_root / config.SPLITS_DIR_NAME / config.TRAIN_FEATURES_FILENAME
    test_features_path = split_root / config.SPLITS_DIR_NAME / config.TEST_FEATURES_FILENAME
    validation_features_path = split_root / config.SPLITS_DIR_NAME / config.VALIDATION_FEATURES_FILENAME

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

    if output_path is None:
        output_path = pipeline_root / config.ACTIVE_DATASET_EXPERIMENT_REPORT_FILENAME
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
    lines.append(f"- Official test accuracy: {best_accuracy}")
    lines.append(f"- Final validation accuracy: {validation_accuracy}")
    lines.append("")
    lines.append("## Train/test/validation split")
    lines.append("")
    lines.append(f"- Train rows: {train_rows if train_rows is not None else 'not available'}")
    lines.append(f"- Test rows: {test_rows if test_rows is not None else 'not available'}")
    lines.append(f"- Validation rows: {validation_rows if validation_rows is not None else 'not available'}")
    lines.append(f"- Training features: `{relative_path(train_features_path)}`")
    lines.append(f"- Testing features: `{relative_path(test_features_path)}`")
    lines.append(f"- Validation features: `{relative_path(validation_features_path)}`")
    lines.append("")
    lines.append(
        "The standardized pipeline stops at feature extraction. Model training uses the dedicated training pipeline, "
        "and final validation uses the dedicated validation pipeline."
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
    lines.append(f"- Training model results: `{relative_path(model_results_path)}`")
    lines.append(f"- Training report: `{relative_path(train_report_path)}`")
    lines.append(f"- Best trained model: `{relative_path(best_model_path)}`")
    lines.append(f"- Feature schema: `{relative_path(feature_schema_path)}`")
    lines.append(f"- Validation predictions: `{relative_path(validation_predictions_path)}`")
    lines.append(f"- Validation report: `{relative_path(validation_report_path)}`")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "This run shows that the active dataset can move through the full workflow: "
        "standardization, preprocessing, segmentation, quality checking, feature extraction, "
        "dedicated model training, and final validation."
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
        "validation_accuracy": validation_accuracy,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "validation_rows": validation_rows,
        "train_features_path": relative_path(train_features_path),
        "test_features_path": relative_path(test_features_path),
        "validation_features_path": relative_path(validation_features_path),
    }


def print_json(data):
    print(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Generate active dataset experiment report.")

    parser.add_argument(
        "--pipeline-root",
        default=str(Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "active_dataset" / config.PIPELINE_DIR_NAME),
    )

    parser.add_argument(
        "--preprocess-dir",
        default=str(Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "active_dataset" / config.PREPROCESSED_DIR_NAME),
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
