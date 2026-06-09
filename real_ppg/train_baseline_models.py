from pathlib import Path
import json

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


FEATURE_FILE = Path("outputs_private/real_ppg_features/ppg_segment_features.csv")
OUTPUT_DIR = Path("outputs_private/real_ppg_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


ID_COLUMNS = {
    "segment_file",
    "subject_id",
    "label",
}


MODEL_SIMPLICITY_RANK = {
    "LDA": 1,
    "Logistic Regression": 2,
    "Decision Tree": 3,
    "KNN": 4,
    "Random Forest": 5,
    "SVM": 6,
}


def load_feature_table():
    df = pd.read_csv(FEATURE_FILE)

    if "label" not in df.columns:
        raise ValueError("Feature table must contain a label column.")

    df = df.dropna()

    # Keep only classes with at least 2 samples so train/test split can work.
    label_counts = df["label"].value_counts()
    valid_labels = label_counts[label_counts >= 2].index
    df = df[df["label"].isin(valid_labels)].copy()

    if df["label"].nunique() < 2:
        raise ValueError("Need at least 2 labels/classes for classification.")

    return df


def build_train_test_split(df):
    y = df["label"]

    feature_columns = [
        col for col in df.columns
        if col not in ID_COLUMNS and pd.api.types.is_numeric_dtype(df[col])
    ]

    X = df[feature_columns]

    n_samples = len(df)
    n_classes = y.nunique()

    # Need at least one sample from each class in test.
    test_count = max(int(round(0.30 * n_samples)), n_classes)

    if test_count >= n_samples:
        raise ValueError("Not enough samples for train/test split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_count,
        random_state=42,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, feature_columns


def get_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        ),
        "LDA": LinearDiscriminantAnalysis(),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=3),
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf"),
        ),
    }


def evaluate_models(X_train, X_test, y_train, y_test):
    models = get_models()
    results = []

    for model_name, model in models.items():
        try:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            result = {
                "model": model_name,
                "accuracy": accuracy_score(y_test, predictions),
                "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
                "precision_macro": precision_score(y_test, predictions, average="macro", zero_division=0),
                "recall_macro": recall_score(y_test, predictions, average="macro", zero_division=0),
                "simplicity_rank": MODEL_SIMPLICITY_RANK.get(model_name, 999),
                "status": "success",
                "error_message": "",
            }

            labels = sorted(y_test.unique())
            cm = confusion_matrix(y_test, predictions, labels=labels)
            cm_df = pd.DataFrame(cm, index=labels, columns=labels)
            cm_df.to_csv(OUTPUT_DIR / f"{model_name.replace(' ', '_').lower()}_confusion_matrix.csv")

        except Exception as error:
            result = {
                "model": model_name,
                "accuracy": None,
                "f1_macro": None,
                "precision_macro": None,
                "recall_macro": None,
                "simplicity_rank": MODEL_SIMPLICITY_RANK.get(model_name, 999),
                "status": "failed",
                "error_message": str(error),
            }

        results.append(result)

    return pd.DataFrame(results)


def choose_best_model(results_df):
    successful = results_df[results_df["status"] == "success"].copy()

    if successful.empty:
        return None, "No model trained successfully."

    successful = successful.sort_values(
        by=["accuracy", "f1_macro", "simplicity_rank"],
        ascending=[False, False, True],
    )

    best = successful.iloc[0]

    tied = successful[
        (successful["accuracy"] == best["accuracy"]) &
        (successful["f1_macro"] == best["f1_macro"])
    ]

    if len(tied) > 1:
        tie_note = (
            "Multiple models tied on accuracy and F1. "
            "Tie was broken using model simplicity rank."
        )
    else:
        tie_note = "Best model selected by accuracy, then F1 score, then model simplicity."

    return best, tie_note


def save_report(results_df, best_model, tie_note, feature_columns, df):
    results_path = OUTPUT_DIR / "baseline_model_results.csv"
    json_path = OUTPUT_DIR / "baseline_model_results.json"
    report_path = OUTPUT_DIR / "baseline_model_report.md"

    results_df.to_csv(results_path, index=False)

    with open(json_path, "w") as f:
        json.dump(results_df.to_dict(orient="records"), f, indent=2)

    with open(report_path, "w") as f:
        f.write("# Baseline PPG Model Comparison\n\n")

        f.write("## Important note\n\n")
        f.write(
            "These are first-pass sanity-check results. "
            "The current label uses the file number as the subject ID, "
            "which still needs to be confirmed with Arfina/Banavar. "
            "Because segments may come from the same recording, these results should not be treated as final research results yet.\n\n"
        )

        f.write("## Dataset summary\n\n")
        f.write(f"- Feature rows: {len(df)}\n")
        f.write(f"- Number of labels/classes: {df['label'].nunique()}\n")
        f.write(f"- Number of features used: {len(feature_columns)}\n\n")

        f.write("## Features used\n\n")
        for col in feature_columns:
            f.write(f"- {col}\n")

        f.write("\n## Model results\n\n")
        f.write(results_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## Best model\n\n")
        if best_model is not None:
            f.write(f"- Model: {best_model['model']}\n")
            f.write(f"- Accuracy: {best_model['accuracy']}\n")
            f.write(f"- F1 macro: {best_model['f1_macro']}\n")
            f.write(f"- Precision macro: {best_model['precision_macro']}\n")
            f.write(f"- Recall macro: {best_model['recall_macro']}\n")
            f.write(f"- Tie-breaker note: {tie_note}\n")
        else:
            f.write(tie_note)

    print("Saved:", results_path)
    print("Saved:", json_path)
    print("Saved:", report_path)


def main():
    df = load_feature_table()

    X_train, X_test, y_train, y_test, feature_columns = build_train_test_split(df)

    print("Feature table rows:", len(df))
    print("Classes:", df["label"].nunique())
    print("Features used:", len(feature_columns))
    print("Train size:", len(X_train))
    print("Test size:", len(X_test))
    print()

    results_df = evaluate_models(X_train, X_test, y_train, y_test)
    best_model, tie_note = choose_best_model(results_df)

    print(results_df)
    print()
    print("Tie-breaker:", tie_note)

    if best_model is not None:
        print("Best model:", best_model["model"])

    save_report(results_df, best_model, tie_note, feature_columns, df)


if __name__ == "__main__":
    main()