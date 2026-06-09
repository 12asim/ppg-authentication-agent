import json
from pathlib import Path

import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "v2"
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(file_path):
    file_path = Path(file_path)

    if file_path.suffix == ".csv":
        return pd.read_csv(file_path)

    if file_path.suffix in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)

    raise ValueError(f"Unsupported file format: {file_path.suffix}")


def combine_datasets_by_rows(file_paths):
    datasets = [load_dataset(path) for path in file_paths]

    first_columns = list(datasets[0].columns)

    for dataset in datasets:
        if list(dataset.columns) != first_columns:
            raise ValueError(
                "Datasets do not have the same columns, so rows cannot be appended."
            )

    combined = pd.concat(datasets, ignore_index=True)

    output_path = OUTPUT_DIR / "combined_by_rows.csv"
    combined.to_csv(output_path, index=False)

    return combined, output_path


def merge_datasets_by_index(file_paths, index_column):
    datasets = [load_dataset(path) for path in file_paths]

    merged = datasets[0]

    for dataset in datasets[1:]:
        merged = pd.merge(merged, dataset, on=index_column, how="inner")

    output_path = OUTPUT_DIR / "merged_by_index.csv"
    merged.to_csv(output_path, index=False)

    return merged, output_path


def get_models():
    return {
        "Random Forest": RandomForestClassifier(random_state=42),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "LDA": LinearDiscriminantAnalysis(),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=3)),
        ]),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC()),
        ]),
    }


def run_model_comparison(dataset, output_prefix, target_column="label", id_column="id"):
    if target_column not in dataset.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    drop_columns = [target_column]

    if id_column in dataset.columns:
        drop_columns.append(id_column)

    x = dataset.drop(columns=drop_columns)
    y = dataset[target_column]

    x = x.select_dtypes(include=["number"])

    if x.empty:
        raise ValueError("No numeric feature columns found.")

    stratify_value = y if y.value_counts().min() >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.33,
        random_state=42,
        stratify=stratify_value,
    )

    results = []

    for model_name, model in get_models().items():
        try:
            model.fit(x_train, y_train)
            predictions = model.predict(x_test)
            accuracy = accuracy_score(y_test, predictions)

            results.append({
                "model": model_name,
                "accuracy": accuracy,
                "status": "success",
                "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            })

        except Exception as error:
            results.append({
                "model": model_name,
                "accuracy": None,
                "status": "failed",
                "error": str(error),
            })

    successful_results = [
        result for result in results if result["status"] == "success"
    ]

    if not successful_results:
        raise RuntimeError("All models failed.")

    best_model = max(successful_results, key=lambda result: result["accuracy"])

    report = {
        "target_column": target_column,
        "feature_columns": list(x.columns),
        "models_tested": results,
        "best_model": best_model,
    }

    old_results_path = OUTPUT_DIR / "model_comparison_results.json"
    old_report_path = OUTPUT_DIR / "model_comparison_report.md"

    if old_results_path.exists():
        old_results_path.unlink()

    if old_report_path.exists():
        old_report_path.unlink()

    results_path = OUTPUT_DIR / f"{output_prefix}_model_comparison_results.json"
    report_path = OUTPUT_DIR / f"{output_prefix}_model_comparison_report.md"

    with open(results_path, "w") as file:
        json.dump(report, file, indent=4)

    best_accuracy = best_model["accuracy"]
    ties = [result for result in successful_results if result["accuracy"] == best_accuracy]
    is_tie = len(ties) > 1

    with open(report_path, "w") as file:
        file.write("# Model Comparison Report\n\n")

        file.write("## Summary\n\n")
        file.write(
            "The agent tested multiple classification models and selected the best model "
            "based on accuracy.\n\n"
        )

        file.write("## Models Tested\n\n")

        for result in results:
            if result["status"] == "success":
                file.write(f"- {result['model']}: accuracy = {result['accuracy']}\n")
            else:
                file.write(f"- {result['model']}: failed — {result['error']}\n")

        file.write("\n## Selected Best Model\n\n")
        file.write(f"- Best model: {best_model['model']}\n")
        file.write(f"- Accuracy: {best_model['accuracy']}\n")
        file.write("- Selection rule: highest test accuracy\n")

        file.write("\n## Notes\n\n")
        file.write(
            "This is a small sample dataset, so accuracy is only used to test the workflow. "
            "It should not be treated as meaningful model performance.\n"
        )

        if is_tie:
            file.write(
                "\nMultiple models tied for best accuracy. The selected model was chosen "
                "based on the current tie-breaking order.\n"
            )

    print("\nModel comparison finished.")
    print("Best model:", best_model["model"])
    print("Accuracy:", best_model["accuracy"])
    print("Saved:", results_path)
    print("Saved:", report_path)

    return report


def demo_combine_rows_and_compare():
    files = [
        DATA_DIR / "classification_part1.csv",
        DATA_DIR / "classification_part2.xlsx",
    ]

    combined, output_path = combine_datasets_by_rows(files)

    print("Combined datasets by rows.")
    print("Saved:", output_path)
    print("Shape:", combined.shape)

    run_model_comparison(combined, output_prefix="row")


def demo_merge_columns_and_compare():
    files = [
        DATA_DIR / "features_a.csv",
        DATA_DIR / "features_b.xlsx",
    ]

    merged, output_path = merge_datasets_by_index(files, index_column="id")

    print("Merged datasets by index column.")
    print("Saved:", output_path)
    print("Shape:", merged.shape)

    run_model_comparison(merged, output_prefix="merged")


def agent_loop():
    print("Agent v2")
    print("Commands:")
    print("- combine rows")
    print("- merge columns")
    print("- compare rows")
    print("- compare merged")
    print("- quit")

    while True:
        user_input = input("\nWhat should I do? ").strip().lower()

        if user_input in ["quit", "exit"]:
            print("bye")
            break

        if "combine" in user_input and "row" in user_input:
            demo_combine_rows_and_compare()
            continue

        if "merge" in user_input or "column" in user_input:
            demo_merge_columns_and_compare()
            continue

        if "compare" in user_input and "row" in user_input:
            demo_combine_rows_and_compare()
            continue

        if "compare" in user_input and "merged" in user_input:
            demo_merge_columns_and_compare()
            continue

        print("Unknown command.")


if __name__ == "__main__":
    agent_loop()