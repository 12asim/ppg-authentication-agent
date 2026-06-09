from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


"""
feature_importance.py

Purpose:
    Train a Random Forest model on the extracted PPG feature table
    and report which features were most important.

Why this matters:
    The baseline model result tells us which model performed best.
    Feature importance tells us which signal features helped the model make decisions.

Input:
    outputs_private/real_ppg_features/ppg_segment_features.csv

Output:
    outputs_private/real_ppg_feature_importance/feature_importance.csv
    outputs_private/real_ppg_feature_importance/feature_importance.png
    outputs_private/real_ppg_feature_importance/feature_importance_report.md

Important:
    This is still based on the current sanity-check setup.
    The subject/session labels still need confirmation.
"""


FEATURE_FILE = Path("outputs_private/real_ppg_features/ppg_segment_features.csv")
OUTPUT_DIR = Path("outputs_private/real_ppg_feature_importance")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


ID_COLUMNS = {
    "segment_file",
    "subject_id",
    "label",
}


def load_features():
    """
    Load the feature table created by extract_features.py.
    """
    df = pd.read_csv(FEATURE_FILE)

    if "label" not in df.columns:
        raise ValueError("Feature table must contain a label column.")

    df = df.dropna()

    return df


def get_feature_columns(df):
    """
    Select only numeric columns that are actual ML features.

    We remove ID/text columns because the model should learn from signal features,
    not file names.
    """
    feature_columns = [
        col for col in df.columns
        if col not in ID_COLUMNS and pd.api.types.is_numeric_dtype(df[col])
    ]

    if not feature_columns:
        raise ValueError("No numeric feature columns found.")

    return feature_columns


def train_random_forest(df, feature_columns):
    """
    Train Random Forest using the same general setup as the baseline model script.
    """
    X = df[feature_columns]
    y = df["label"]

    n_samples = len(df)
    n_classes = y.nunique()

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

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    return model, accuracy


def save_feature_importance(model, feature_columns, accuracy):
    """
    Save feature importance values to CSV, plot, and Markdown report.
    """
    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_,
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False,
    )

    csv_path = OUTPUT_DIR / "feature_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    # Plot top 15 features.
    top_features = importance_df.head(15).copy()

    plt.figure(figsize=(10, 5))
    plt.bar(top_features["feature"], top_features["importance"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Importance")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()

    plot_path = OUTPUT_DIR / "feature_importance.png"
    plt.savefig(plot_path)
    plt.close()

    report_path = OUTPUT_DIR / "feature_importance_report.md"

    with open(report_path, "w") as f:
        f.write("# Random Forest Feature Importance\n\n")

        f.write("## Purpose\n\n")
        f.write(
            "This report shows which baseline PPG features were most important "
            "for the Random Forest model.\n\n"
        )

        f.write("## Important limitation\n\n")
        f.write(
            "This is still based on the current segment-level sanity-check setup. "
            "The file-number label assumption and session protocol still need confirmation.\n\n"
        )

        f.write("## Model\n\n")
        f.write("- Model: Random Forest\n")
        f.write(f"- Test accuracy from this run: {accuracy:.4f}\n\n")

        f.write("## Top features\n\n")
        f.write(importance_df.head(15).to_markdown(index=False))
        f.write("\n")

    print("Saved:", csv_path)
    print("Saved:", plot_path)
    print("Saved:", report_path)

    print()
    print("Top 10 features:")
    print(importance_df.head(10))


def main():
    df = load_features()
    feature_columns = get_feature_columns(df)

    print("Rows:", len(df))
    print("Labels/classes:", df["label"].nunique())
    print("Features:", len(feature_columns))
    print()

    model, accuracy = train_random_forest(df, feature_columns)

    print("Random Forest accuracy:", accuracy)
    print()

    save_feature_importance(model, feature_columns, accuracy)


if __name__ == "__main__":
    main()