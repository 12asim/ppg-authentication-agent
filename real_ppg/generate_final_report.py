from pathlib import Path

import pandas as pd


"""
generate_final_report.py

Purpose:
    Combine the main outputs of the real PPG pipeline into one clean Markdown report.

Why this matters:
    The pipeline creates many separate outputs:
        - preprocessing summary
        - segment summary
        - quality summary
        - feature table
        - model results
        - feature importance
        - protocol report

    This script pulls the important parts into one final report.

Output:
    outputs_private/real_ppg_final_report.md

Important:
    This report summarizes the current baseline pipeline.
    It still includes the limitation that the current dataset appears to have only one session.
"""


OUTPUT_REPORT = Path("outputs_private/real_ppg_final_report.md")

PREPROCESSING_SUMMARY = Path("outputs_private/real_ppg/preprocessing_summary.csv")
SEGMENT_SUMMARY = Path("outputs_private/real_ppg_segments/segment_summary.csv")
QUALITY_SUMMARY = Path("outputs_private/real_ppg_quality/quality_summary.csv")
FEATURE_TABLE = Path("outputs_private/real_ppg_features/ppg_segment_features.csv")
MODEL_RESULTS = Path("outputs_private/real_ppg_models/baseline_model_results.csv")
FEATURE_IMPORTANCE = Path("outputs_private/real_ppg_feature_importance/feature_importance.csv")
PROTOCOL_REPORT = Path("outputs_private/real_ppg_protocol/evaluation_protocol_report.md")


def read_csv(path):
    """
    Read a CSV file and fail clearly if it does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    return pd.read_csv(path)


def get_best_model(model_results):
    """
    Select the best model using the same logic as train_baseline_models.py:
        1. highest accuracy
        2. highest F1 macro
        3. lowest simplicity rank
    """
    successful = model_results[model_results["status"] == "success"].copy()

    if successful.empty:
        return None

    successful = successful.sort_values(
        by=["accuracy", "f1_macro", "simplicity_rank"],
        ascending=[False, False, True],
    )

    return successful.iloc[0]


def load_protocol_text():
    """
    Load the protocol report if it exists.
    """
    if not PROTOCOL_REPORT.exists():
        return "Protocol report was not found."

    return PROTOCOL_REPORT.read_text()


def main():
    preprocessing_df = read_csv(PREPROCESSING_SUMMARY)
    segment_df = read_csv(SEGMENT_SUMMARY)
    quality_df = read_csv(QUALITY_SUMMARY)
    feature_df = read_csv(FEATURE_TABLE)
    model_results_df = read_csv(MODEL_RESULTS)
    importance_df = read_csv(FEATURE_IMPORTANCE)

    best_model = get_best_model(model_results_df)

    total_files = len(preprocessing_df)
    total_segments = len(segment_df)
    passed_segments = int(quality_df["passed_quality_check"].sum())
    rejected_segments = int((~quality_df["passed_quality_check"]).sum())

    feature_rows = len(feature_df)
    num_labels = feature_df["label"].nunique()

    feature_columns = [
        col for col in feature_df.columns
        if col not in {"segment_file", "subject_id", "label"}
        and pd.api.types.is_numeric_dtype(feature_df[col])
    ]

    with open(OUTPUT_REPORT, "w") as f:
        f.write("# Real PPG Pipeline Final Report\n\n")

        f.write("## Pipeline summary\n\n")
        f.write(
            "This report summarizes the current real PPG pipeline. "
            "The pipeline loads processed PPG CSV files, preprocesses the signals, "
            "segments them, runs quality checks, extracts baseline features, "
            "trains multiple ML models, checks the evaluation protocol, and reports feature importance.\n\n"
        )

        f.write("## Pipeline steps\n\n")
        f.write("1. Preprocess raw PPG files\n")
        f.write("2. Segment preprocessed signals\n")
        f.write("3. Run segment quality check\n")
        f.write("4. Extract baseline features\n")
        f.write("5. Train and compare baseline ML models\n")
        f.write("6. Check evaluation protocol\n")
        f.write("7. Analyze Random Forest feature importance\n\n")

        f.write("## Data and processing summary\n\n")
        f.write(f"- Raw PPG files processed: {total_files}\n")
        f.write(f"- Total segments created: {total_segments}\n")
        f.write(f"- Good segments after quality check: {passed_segments}\n")
        f.write(f"- Rejected segments: {rejected_segments}\n")
        f.write(f"- Feature rows: {feature_rows}\n")
        f.write(f"- Labels/classes: {num_labels}\n")
        f.write(f"- Numeric features used: {len(feature_columns)}\n\n")

        f.write("## Quality check summary\n\n")
        rejection_counts = quality_df["rejection_reasons"].fillna("").value_counts()
        f.write(rejection_counts.to_markdown())
        f.write("\n\n")

        f.write("## Baseline model results\n\n")
        f.write(model_results_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## Best baseline model\n\n")

        if best_model is not None:
            f.write(f"- Model: {best_model['model']}\n")
            f.write(f"- Accuracy: {best_model['accuracy']:.4f}\n")
            f.write(f"- F1 macro: {best_model['f1_macro']:.4f}\n")
            f.write(f"- Precision macro: {best_model['precision_macro']:.4f}\n")
            f.write(f"- Recall macro: {best_model['recall_macro']:.4f}\n\n")
        else:
            f.write("No successful model result found.\n\n")

        f.write("## Top Random Forest features\n\n")
        f.write(
            "These are the features the Random Forest used most heavily in the current baseline setup.\n\n"
        )
        f.write(importance_df.head(10).to_markdown(index=False))
        f.write("\n\n")

        f.write("## Important limitation\n\n")
        f.write(
            "The current result should be treated as a segment-level sanity check, "
            "not final authentication performance. The protocol check found only one apparent session, R0. "
            "Because of this, a session-based train/test split is not possible with the current processed dataset alone. "
            "Segments from the same recording may appear in both training and testing, which can inflate performance.\n\n"
        )

        f.write("## Protocol report excerpt\n\n")
        f.write(load_protocol_text())
        f.write("\n\n")

        f.write("## Next steps\n\n")
        f.write("1. Confirm whether file numbers like 001 and 002 are true subject IDs.\n")
        f.write("2. Confirm what R0 means.\n")
        f.write("3. Ask whether other sessions like R1/R2 exist.\n")
        f.write("4. Confirm whether a metadata/label file exists.\n")
        f.write("5. Improve evaluation protocol after label/session meaning is confirmed.\n")
        f.write("6. Build a verification-style experiment with genuine/impostor comparisons.\n")
        f.write("7. Connect this pipeline to the LLM agent tool-calling layer.\n")

    print("Saved final report:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()