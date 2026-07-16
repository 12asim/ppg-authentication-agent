from pathlib import Path
import argparse
import json
import math

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


def clean_float(value, digits=5):
    try:
        value = float(value)
    except Exception:
        return None

    if not math.isfinite(value):
        return None

    return round(value, digits)


def load_inputs(split_root, train_output_dir):
    split_root = Path(split_root)
    train_output_dir = Path(train_output_dir)

    validation_path = split_root / config.SPLITS_DIR_NAME / config.VALIDATION_FEATURES_FILENAME
    model_path = train_output_dir / config.BEST_MODEL_FILENAME
    schema_path = train_output_dir / config.FEATURE_SCHEMA_FILENAME

    if not validation_path.exists():
        raise FileNotFoundError(f"Missing validation split: {validation_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Missing trained model: {model_path}")

    if not schema_path.exists():
        raise FileNotFoundError(f"Missing feature schema: {schema_path}")

    validation_df = pd.read_csv(validation_path)
    model = joblib.load(model_path)
    schema = json.loads(schema_path.read_text())

    return validation_df, model, schema, validation_path, model_path, schema_path


def prepare_validation_features(validation_df, schema):
    feature_columns = schema["feature_columns"]
    target_column = schema.get("target_column", "subject_id")
    train_medians = schema.get("train_medians", {})

    missing_features = [col for col in feature_columns if col not in validation_df.columns]

    if missing_features:
        raise ValueError(f"Validation data is missing feature columns: {missing_features}")

    if target_column not in validation_df.columns:
        raise ValueError(f"Validation data is missing target column: {target_column}")

    clean_df = validation_df.copy()

    clean_df[feature_columns] = clean_df[feature_columns].replace([np.inf, -np.inf], np.nan)

    for col in feature_columns:
        fill_value = train_medians.get(col, None)

        if fill_value is None:
            fill_value = clean_df[col].median()

        clean_df[col] = clean_df[col].fillna(fill_value)

    X_validation = clean_df[feature_columns]
    y_validation = clean_df[target_column].astype(str)

    return X_validation, y_validation, feature_columns, target_column


def write_report(
    output_dir,
    validation_path,
    model_path,
    schema_path,
    validation_df,
    feature_columns,
    y_validation,
    validation_pred,
    accuracy,
    best_model_name,
):
    output_dir = Path(output_dir)

    report_path = output_dir / config.VALIDATION_PIPELINE_REPORT_FILENAME

    labels = sorted(set(y_validation.astype(str)) | set(pd.Series(validation_pred).astype(str)))

    cm = confusion_matrix(y_validation, validation_pred, labels=labels)
    class_report = classification_report(y_validation, validation_pred, zero_division=0)

    lines = []
    lines.append("# Validation pipeline report")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append("This pipeline uses the final untouched 20% validation split.")
    lines.append("")
    lines.append("It loads the trained model and feature schema from the training pipeline.")
    lines.append("")
    lines.append("It does not train or tune any model.")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Validation features: `{validation_path}`")
    lines.append(f"- Trained model: `{model_path}`")
    lines.append(f"- Feature schema: `{schema_path}`")
    lines.append(f"- Best model from training pipeline: {best_model_name}")
    lines.append(f"- Validation rows: {len(validation_df)}")
    lines.append(f"- Validation subjects: {validation_df['subject_id'].astype(str).nunique()}")
    lines.append(f"- Feature count: {len(feature_columns)}")
    lines.append("")
    lines.append("## Validation result")
    lines.append("")
    lines.append(f"- Validation accuracy: {clean_float(accuracy)}")
    lines.append("")
    lines.append("## Classification report")
    lines.append("")
    lines.append("```text")
    lines.append(class_report)
    lines.append("```")
    lines.append("")
    lines.append("## Confusion matrix labels")
    lines.append("")
    lines.append(", ".join(labels))
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("This is the final held-out validation result.")
    lines.append("The model was selected before this step using only the training and test splits.")
    lines.append("This keeps the validation split separate from model selection.")

    report_path.write_text("\n".join(lines))

    cm_path = output_dir / "validation_confusion_matrix.csv"
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(cm_path)

    return report_path, cm_path


def run_validation_pipeline(split_root, train_output_dir, output_dir):
    split_root = Path(split_root)
    train_output_dir = Path(train_output_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_df, model, schema, validation_path, model_path, schema_path = load_inputs(
        split_root=split_root,
        train_output_dir=train_output_dir,
    )

    X_validation, y_validation, feature_columns, target_column = prepare_validation_features(
        validation_df=validation_df,
        schema=schema,
    )

    validation_pred = model.predict(X_validation)
    accuracy = accuracy_score(y_validation, validation_pred)

    predictions_path = output_dir / "validation_predictions.csv"

    pred_df = validation_df.copy()
    pred_df["true_subject_id"] = y_validation.values
    pred_df["predicted_subject_id"] = validation_pred
    pred_df["prediction_correct"] = (
        pred_df["true_subject_id"].astype(str)
        == pred_df["predicted_subject_id"].astype(str)
    )
    pred_df.to_csv(predictions_path, index=False)

    best_model_name = schema.get("best_model_name", "unknown")

    report_path, cm_path = write_report(
        output_dir=output_dir,
        validation_path=validation_path,
        model_path=model_path,
        schema_path=schema_path,
        validation_df=validation_df,
        feature_columns=feature_columns,
        y_validation=y_validation,
        validation_pred=validation_pred,
        accuracy=accuracy,
        best_model_name=best_model_name,
    )

    result = {
        "success": True,
        "message": "Validation pipeline completed.",
        "split_root": str(split_root),
        "train_output_dir": str(train_output_dir),
        "output_dir": str(output_dir),
        "validation_rows": len(validation_df),
        "validation_subjects": int(validation_df["subject_id"].astype(str).nunique()),
        "feature_count": len(feature_columns),
        "best_model_name": best_model_name,
        "validation_accuracy": clean_float(accuracy),
        "validation_predictions_path": str(predictions_path),
        "validation_report_path": str(report_path),
        "validation_confusion_matrix_path": str(cm_path),
    }

    print(json.dumps(result, indent=2))

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Validate the saved best model on the final untouched 20% validation split."
    )

    parser.add_argument(
        "--split-root",
        required=True,
        help="Folder containing splits/validation_features.csv.",
    )

    parser.add_argument(
        "--train-output-dir",
        required=True,
        help="Training pipeline output folder containing best_model.joblib and feature_schema.json.",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output folder for validation predictions and report.",
    )

    args = parser.parse_args()

    run_validation_pipeline(
        split_root=args.split_root,
        train_output_dir=args.train_output_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
