from pathlib import Path
import argparse
import json
import math
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


NON_FEATURE_COLUMNS = {
    "subject_id",
    "session_id",
    "source_file",
    "segment_file",
    "segment_index",
    "file_path",
    "standardized_file",
    "preprocessed_file",
    "quality_flag",
    "quality_reason",
    "split",
}


def clean_float(value, digits=5):
    try:
        value = float(value)
    except Exception:
        return None

    if not math.isfinite(value):
        return None

    return round(value, digits)


def load_split(split_root):
    split_root = Path(split_root)

    train_path = split_root / config.SPLITS_DIR_NAME / config.TRAIN_FEATURES_FILENAME
    test_path = split_root / config.SPLITS_DIR_NAME / config.TEST_FEATURES_FILENAME

    if not train_path.exists():
        raise FileNotFoundError(f"Missing train split: {train_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Missing test split: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    return train_df, test_df, train_path, test_path


def choose_feature_columns(train_df, test_df):
    numeric_cols = []

    for col in train_df.columns:
        if col in NON_FEATURE_COLUMNS:
            continue

        if col not in test_df.columns:
            continue

        if pd.api.types.is_numeric_dtype(train_df[col]):
            numeric_cols.append(col)

    if not numeric_cols:
        raise ValueError("No numeric feature columns found.")

    return numeric_cols


def prepare_xy(train_df, test_df, feature_columns):
    if "subject_id" not in train_df.columns or "subject_id" not in test_df.columns:
        raise ValueError("Both train and test features must contain subject_id.")

    train_clean = train_df.copy()
    test_clean = test_df.copy()

    train_clean[feature_columns] = train_clean[feature_columns].replace([np.inf, -np.inf], np.nan)
    test_clean[feature_columns] = test_clean[feature_columns].replace([np.inf, -np.inf], np.nan)

    train_medians = train_clean[feature_columns].median(numeric_only=True)

    train_clean[feature_columns] = train_clean[feature_columns].fillna(train_medians)
    test_clean[feature_columns] = test_clean[feature_columns].fillna(train_medians)

    X_train = train_clean[feature_columns]
    y_train = train_clean["subject_id"].astype(str)

    X_test = test_clean[feature_columns]
    y_test = test_clean["subject_id"].astype(str)

    return X_train, y_train, X_test, y_test, train_medians


def build_models():
    return {
        "Random Forest": RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "LDA": make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(),
        ),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                probability=True,
                class_weight="balanced",
                random_state=42,
            ),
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
            class_weight="balanced",
        ),
    }


def filter_models(models, selected_model_names=None):
    if selected_model_names is None:
        return models

    selected_model_names = list(selected_model_names)
    missing_models = [name for name in selected_model_names if name not in models]

    if missing_models:
        raise ValueError(f"Unknown model name(s): {missing_models}")

    return {name: models[name] for name in selected_model_names}


def train_and_test_models(X_train, y_train, X_test, y_test, selected_model_names=None):
    models = build_models()
    models = filter_models(models, selected_model_names=selected_model_names)

    result_rows = []
    trained_models = {}
    predictions_by_model = {}

    for model_name, model in models.items():
        row = {
            "model": model_name,
            "status": "ok",
            "message": "",
            "train_accuracy": None,
            "test_accuracy": None,
            "generalization_gap": None,
        }

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_train)

            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)

            train_accuracy = accuracy_score(y_train, train_pred)
            test_accuracy = accuracy_score(y_test, test_pred)

            row["train_accuracy"] = clean_float(train_accuracy)
            row["test_accuracy"] = clean_float(test_accuracy)
            row["generalization_gap"] = clean_float(train_accuracy - test_accuracy)

            trained_models[model_name] = model
            predictions_by_model[model_name] = test_pred

        except Exception as error:
            row["status"] = "failed"
            row["message"] = str(error)

        result_rows.append(row)

    results_df = pd.DataFrame(result_rows)

    successful = results_df[results_df["status"] == "ok"].copy()

    if successful.empty:
        raise RuntimeError("No models trained successfully.")

    best_row = successful.sort_values("test_accuracy", ascending=False).iloc[0]
    best_model_name = str(best_row["model"])

    return results_df, trained_models, predictions_by_model, best_model_name


def write_report(
    output_dir,
    train_path,
    test_path,
    train_df,
    test_df,
    feature_columns,
    results_df,
    best_model_name,
    y_test,
    best_test_pred,
):
    report_path = output_dir / config.TRAIN_PIPELINE_REPORT_FILENAME

    best_results = results_df[results_df["model"] == best_model_name].iloc[0]

    labels = sorted(set(y_test.astype(str)) | set(pd.Series(best_test_pred).astype(str)))

    cm = confusion_matrix(y_test, best_test_pred, labels=labels)
    class_report = classification_report(y_test, best_test_pred, zero_division=0)

    lines = []
    lines.append("# Training pipeline report")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append("This pipeline uses the 60% training split to train models and the 20% test split to compare them.")
    lines.append("")
    lines.append("The final 20% validation split is not used here.")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Train features: `{train_path}`")
    lines.append(f"- Test features: `{test_path}`")
    lines.append(f"- Train rows: {len(train_df)}")
    lines.append(f"- Test rows: {len(test_df)}")
    lines.append(f"- Train subjects: {train_df['subject_id'].astype(str).nunique()}")
    lines.append(f"- Test subjects: {test_df['subject_id'].astype(str).nunique()}")
    lines.append(f"- Feature count: {len(feature_columns)}")
    lines.append("")
    lines.append("## Model comparison")
    lines.append("")
    lines.append(results_df.to_markdown(index=False))
    lines.append("")
    lines.append("## Best model")
    lines.append("")
    lines.append(f"- Best model: {best_model_name}")
    lines.append(f"- Train accuracy: {best_results['train_accuracy']}")
    lines.append(f"- Test accuracy: {best_results['test_accuracy']}")
    lines.append(f"- Generalization gap: {best_results['generalization_gap']}")
    lines.append("")
    lines.append("## Classification report for best model")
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
    lines.append("This report selects the best model using the test split only.")
    lines.append("The validation split should remain untouched until the separate validation pipeline runs.")

    report_path.write_text("\n".join(lines))

    cm_path = output_dir / "best_model_confusion_matrix.csv"
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(cm_path)

    return report_path, cm_path


def run_train_pipeline(split_root, output_dir, selected_model_names=None):
    split_root = Path(split_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, train_path, test_path = load_split(split_root)
    feature_columns = choose_feature_columns(train_df, test_df)

    X_train, y_train, X_test, y_test, train_medians = prepare_xy(
        train_df=train_df,
        test_df=test_df,
        feature_columns=feature_columns,
    )

    results_df, trained_models, predictions_by_model, best_model_name = train_and_test_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        selected_model_names=selected_model_names,
    )

    best_model = trained_models[best_model_name]
    best_test_pred = predictions_by_model[best_model_name]

    results_path = output_dir / config.MODEL_RESULTS_FILENAME
    results_df.to_csv(results_path, index=False)

    all_models_path = output_dir / "all_models.joblib"
    best_model_path = output_dir / config.BEST_MODEL_FILENAME
    feature_schema_path = output_dir / config.FEATURE_SCHEMA_FILENAME
    test_predictions_path = output_dir / "test_predictions.csv"

    joblib.dump(trained_models, all_models_path)
    joblib.dump(best_model, best_model_path)

    feature_schema = {
        "feature_columns": feature_columns,
        "target_column": "subject_id",
        "best_model_name": best_model_name,
        "train_medians": {key: clean_float(value) for key, value in train_medians.to_dict().items()},
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_subject_count": int(train_df["subject_id"].astype(str).nunique()),
        "test_subject_count": int(test_df["subject_id"].astype(str).nunique()),
    }

    feature_schema_path.write_text(json.dumps(feature_schema, indent=2))

    pred_df = test_df.copy()
    pred_df["true_subject_id"] = y_test.values
    pred_df["predicted_subject_id"] = best_test_pred
    pred_df["prediction_correct"] = pred_df["true_subject_id"].astype(str) == pred_df["predicted_subject_id"].astype(str)
    pred_df.to_csv(test_predictions_path, index=False)

    report_path, cm_path = write_report(
        output_dir=output_dir,
        train_path=train_path,
        test_path=test_path,
        train_df=train_df,
        test_df=test_df,
        feature_columns=feature_columns,
        results_df=results_df,
        best_model_name=best_model_name,
        y_test=y_test,
        best_test_pred=best_test_pred,
    )

    best_result = results_df[results_df["model"] == best_model_name].iloc[0].to_dict()

    result = {
        "success": True,
        "message": "Training pipeline completed.",
        "split_root": str(split_root),
        "output_dir": str(output_dir),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "feature_count": len(feature_columns),
        "model_count": len(results_df),
        "best_model": best_model_name,
        "best_train_accuracy": best_result.get("train_accuracy"),
        "best_test_accuracy": best_result.get("test_accuracy"),
        "best_generalization_gap": best_result.get("generalization_gap"),
        "best_model_path": str(best_model_path),
        "all_models_path": str(all_models_path),
        "feature_schema_path": str(feature_schema_path),
        "model_results_path": str(results_path),
        "test_predictions_path": str(test_predictions_path),
        "report_path": str(report_path),
        "confusion_matrix_path": str(cm_path),
    }

    print(json.dumps(result, indent=2))

    return result


def main():
    parser = argparse.ArgumentParser(description="Train models on the 60% split and compare them on the 20% test split.")

    parser.add_argument(
        "--split-root",
        required=True,
        help="Folder containing splits/train_features.csv and splits/test_features.csv.",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output folder for trained models, schema, predictions, and report.",
    )

    args = parser.parse_args()

    run_train_pipeline(
        split_root=args.split_root,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
