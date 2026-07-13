# json lets us save Python dictionaries/lists into a .json file.
# We use it for saving model comparison results in a structured format.
import json

# pathlib gives us a cleaner way to work with file and folder paths.
from pathlib import Path

# pandas is used for loading, combining, merging, and saving tabular data.
import pandas as pd

# Machine learning models and tools from scikit-learn.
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


# BASE_DIR points to the main project folder.
# __file__ is the path of this file: v2/agent_v2.py
# .parents[1] moves up one level from v2/ to the project root.
BASE_DIR = Path(__file__).resolve().parents[1]

# Folder where our sample v2 datasets are stored.
DATA_DIR = BASE_DIR / "data" / "v2"

# Folder where Agent v2 saves outputs.
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

# Create output folder if it does not already exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(file_path):
    """
    Load one dataset file.

    Supports:
    - CSV files
    - Excel files

    This matches Banavar's point that each dataset may come in
    a different file format.
    """

    # Convert file_path into a Path object so we can check suffix easily.
    file_path = Path(file_path)

    # If the file ends with .csv, load it using pandas read_csv.
    if file_path.suffix == ".csv":
        return pd.read_csv(file_path)

    # If the file ends with .xlsx or .xls, load it using pandas read_excel.
    if file_path.suffix in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)

    # If the file type is not supported, stop the program with a clear error.
    raise ValueError(f"Unsupported file format: {file_path.suffix}")


def combine_datasets_by_rows(file_paths):
    """
    Combine multiple datasets by adding rows.

    Used when:
    - files have the same columns
    - files have different data points / different rows

    Example:
    file 1: rows 1-6
    file 2: rows 7-12

    Final result:
    one bigger dataset with rows 1-12
    """

    # Load every file path into a pandas DataFrame.
    datasets = [load_dataset(path) for path in file_paths]

    # Store the column names from the first dataset.
    first_columns = list(datasets[0].columns)

    # Before stacking rows, make sure every dataset has the same columns.
    # If columns are different, row-combining would be wrong.
    for dataset in datasets:
        if list(dataset.columns) != first_columns:
            raise ValueError("Datasets do not have the same columns, so rows cannot be appended.")

    # Stack the datasets vertically.
    # ignore_index=True resets row numbers from 0, 1, 2, ...
    combined = pd.concat(datasets, ignore_index=True)

    # Save the combined dataset.
    output_path = OUTPUT_DIR / "combined_by_rows.csv"
    combined.to_csv(output_path, index=False)

    # Return both the DataFrame and the saved path.
    return combined, output_path


def merge_datasets_by_index(file_paths, index_column):
    """
    Merge multiple datasets by a shared index column.

    Used when:
    - files refer to the same data points
    - features are split across different files
    - each file has one shared ID/index column

    Example:
    file A: id, feature_1, feature_2, label
    file B: id, feature_3, feature_4

    Final result:
    id, feature_1, feature_2, label, feature_3, feature_4
    """

    # Load all files into DataFrames.
    datasets = [load_dataset(path) for path in file_paths]

    # Start with the first dataset.
    merged = datasets[0]

    # Merge every other dataset into the first one using the index column.
    for dataset in datasets[1:]:
        # how="inner" keeps only rows where the ID exists in both files.
        merged = pd.merge(merged, dataset, on=index_column, how="inner")

    # Save the merged dataset.
    output_path = OUTPUT_DIR / "merged_by_index.csv"
    merged.to_csv(output_path, index=False)

    return merged, output_path


def get_models():
    """
    Create the machine learning models we want to compare.

    The agent will test all of these models and pick the best one.
    """

    return {
        # Random Forest: ensemble of decision trees.
        # Good general baseline model.
        "Random Forest": RandomForestClassifier(random_state=42),

        # Logistic Regression works better when features are scaled,
        # so we use a Pipeline with StandardScaler first.
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),

        # LDA = Linear Discriminant Analysis.
        # Useful baseline for classification.
        "LDA": LinearDiscriminantAnalysis(),

        # KNN also depends on distance, so scaling matters.
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=3))
        ]),

        # Decision Tree: simple tree-based classifier.
        "Decision Tree": DecisionTreeClassifier(random_state=42),

        # SVM also benefits from feature scaling.
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC())
        ]),
    }


def run_model_comparison(dataset, output_prefix, target_column="label", id_column="id"):
    """
    Run multiple ML models on a dataset, compare results,
    and select the best model.

    This is the main "model decision" part of Agent v2.

    output_prefix controls the output file names:
    - row_model_comparison_report.md
    - merged_model_comparison_report.md
    """

    # Make sure the target column exists.
    # The target column is what the model tries to predict.
    if target_column not in dataset.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    # Columns we do NOT want as input features.
    # label = target/output
    # id = identifier, not a useful model feature
    drop_columns = [target_column]

    if id_column in dataset.columns:
        drop_columns.append(id_column)

    # x = input features
    # y = target labels/classes
    x = dataset.drop(columns=drop_columns)
    y = dataset[target_column]

    # Keep only numeric columns.
    # Most sklearn models cannot directly train on text columns.
    x = x.select_dtypes(include=["number"])

    # If no numeric features exist, the model cannot train.
    if x.empty:
        raise ValueError("No numeric feature columns found.")

    # Stratify means train/test split keeps similar class balance.
    # But stratify fails if a class has fewer than 2 examples.
    # So we only use it when every class appears at least twice.
    stratify_value = y if y.value_counts().min() >= 2 else None

    # Split dataset into training and testing sets.
    # Training set teaches the model.
    # Test set checks how well it performs on unseen data.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.33,
        random_state=42,
        stratify=stratify_value
    )

    # This list will store result info for every model.
    results = []

    # Loop through every model from get_models().
    for model_name, model in get_models().items():
        try:
            # Train the model on training data.
            model.fit(x_train, y_train)

            # Predict labels for test data.
            predictions = model.predict(x_test)

            # Compare predictions to true answers.
            accuracy = accuracy_score(y_test, predictions)

            # Store successful result.
            results.append({
                "model": model_name,
                "accuracy": accuracy,
                "status": "success",
                "confusion_matrix": confusion_matrix(y_test, predictions).tolist()
            })

        except Exception as error:
            # If a model fails, keep going instead of crashing the whole agent.
            results.append({
                "model": model_name,
                "accuracy": None,
                "status": "failed",
                "error": str(error)
            })

    # Keep only models that worked.
    successful_results = [result for result in results if result["status"] == "success"]

    # If every model failed, stop with a clear error.
    if not successful_results:
        raise RuntimeError("All models failed.")

    # Pick the model with the highest accuracy.
    # If multiple models tie, Python chooses the first one it sees.
    best_model = max(successful_results, key=lambda result: result["accuracy"])

    # This dictionary is what we save to JSON.
    report = {
        "target_column": target_column,
        "feature_columns": list(x.columns),
        "models_tested": results,
        "best_model": best_model
    }

    # These are old generic files from the earlier version.
    # Delete them if they exist so the output folder stays clean.
    old_results_path = OUTPUT_DIR / "model_comparison_results.json"
    old_report_path = OUTPUT_DIR / "model_comparison_report.md"

    if old_results_path.exists():
        old_results_path.unlink()

    if old_report_path.exists():
        old_report_path.unlink()

    # New output file names use output_prefix.
    # Example:
    # row_model_comparison_results.json
    # merged_model_comparison_results.json
    results_path = OUTPUT_DIR / f"{output_prefix}_model_comparison_results.json"
    report_path = OUTPUT_DIR / f"{output_prefix}_model_comparison_report.md"

    # Save structured machine-readable results.
    with open(results_path, "w") as file:
        json.dump(report, file, indent=4)

    # Check whether multiple models got the same best accuracy.
    best_accuracy = best_model["accuracy"]
    ties = [r for r in successful_results if r["accuracy"] == best_accuracy]
    is_tie = len(ties) > 1

    # Save human-readable Markdown report.
    with open(report_path, "w") as file:
        file.write("# Model Comparison Report\n\n")

        file.write("## Summary\n\n")
        file.write("The agent tested multiple classification models and selected the best model based on accuracy.\n\n")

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
            "Note: This is a small sample dataset, so accuracy is only used to test the workflow. "
            "It should not be treated as meaningful model performance.\n"
        )

        if is_tie:
            file.write(
                "\nMultiple models tied for best accuracy. "
                "The selected model was chosen based on the current tie-breaking order.\n"
            )

    # Print summary to terminal.
    print("\nModel comparison finished.")
    print("Best model:", best_model["model"])
    print("Accuracy:", best_model["accuracy"])
    print("Saved:", results_path)
    print("Saved:", report_path)

    return report


def demo_combine_rows_and_compare():
    """
    Demo workflow 1:
    Combine two files by rows, then compare models.
    """

    # These two files have the same columns but different rows.
    files = [
        DATA_DIR / "classification_part1.csv",
        DATA_DIR / "classification_part2.xlsx"
    ]

    # Combine the files into one larger dataset.
    combined, output_path = combine_datasets_by_rows(files)

    print("Combined datasets by rows.")
    print("Saved:", output_path)
    print("Shape:", combined.shape)

    # Run model comparison on the combined dataset.
    run_model_comparison(combined, output_prefix="row")


def demo_merge_columns_and_compare():
    """
    Demo workflow 2:
    Merge two files by index column, then compare models.
    """

    # These two files share the same id column,
    # but they have different feature columns.
    files = [
        DATA_DIR / "features_a.csv",
        DATA_DIR / "features_b.xlsx"
    ]

    # Merge the files horizontally using id.
    merged, output_path = merge_datasets_by_index(files, index_column="id")

    print("Merged datasets by index column.")
    print("Saved:", output_path)
    print("Shape:", merged.shape)

    # Run model comparison on the merged dataset.
    run_model_comparison(merged, output_prefix="merged")


def agent_loop():
    """
    Simple command-line agent loop.

    This is not a full LLM agent.
    It is a rule-based agent interface for testing the tools.
    """

    print("Agent v2")
    print("Commands:")
    print("- combine rows")
    print("- merge columns")
    print("- compare rows")
    print("- compare merged")
    print("- quit")

    while True:
        # Ask user what to do.
        user_input = input("\nWhat should I do? ").strip().lower()

        # Exit command.
        if user_input in ["quit", "exit"]:
            print("bye")
            break

        # If command mentions combine + row, run row-combination workflow.
        if "combine" in user_input and "row" in user_input:
            demo_combine_rows_and_compare()
            continue

        # If command mentions merge or column, run column-merge workflow.
        if "merge" in user_input or "column" in user_input:
            demo_merge_columns_and_compare()
            continue

        # Alternate way to trigger row comparison.
        if "compare" in user_input and "row" in user_input:
            demo_combine_rows_and_compare()
            continue

        # Alternate way to trigger merged comparison.
        if "compare" in user_input and "merged" in user_input:
            demo_merge_columns_and_compare()
            continue

        # If none of the rules match, the agent does not know what to do.
        print("Unknown command.")


# This means:
# only run agent_loop() when this file is executed directly.
# Do not run it automatically if another file imports this file.
if __name__ == "__main__":
    agent_loop()