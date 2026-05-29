import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "sample_student_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

RESULTS_FILE = OUTPUT_DIR / "pipeline_results.json"
REPORT_FILE = OUTPUT_DIR / "pipeline_report.md"
MATRIX_FILE = OUTPUT_DIR / "confusion_matrix.png"


def load_data():
    return pd.read_csv(DATA_FILE)


def run_pipeline():
    OUTPUT_DIR.mkdir(exist_ok=True)

    data = load_data()

    x = data[["hours_studied", "sleep_hours", "attendance", "assignments_done"]]
    y = data["result"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    labels = ["fail", "pass"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    results = {
        "dataset": "sample_student_data.csv",
        "model": "Random Forest Classifier",
        "task": "classification",
        "target": "pass/fail",
        "accuracy": accuracy,
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix.tolist()
    }

    with open(RESULTS_FILE, "w") as file:
        json.dump(results, file, indent=4)

    plt.imshow(matrix)
    plt.title("Student Pass/Fail Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], labels)
    plt.yticks([0, 1], labels)

    for row in range(len(labels)):
        for col in range(len(labels)):
            plt.text(col, row, matrix[row][col], ha="center", va="center")

    plt.colorbar()
    plt.tight_layout()
    plt.savefig(MATRIX_FILE)
    plt.close()

    with open(REPORT_FILE, "w") as file:
        file.write("# Pipeline Report\n\n")
        file.write("## Summary\n\n")
        file.write("This prototype trains a Random Forest classifier on a simple student dataset.\n\n")
        file.write("## Task\n\n")
        file.write("- Type: classification\n")
        file.write("- Target: pass/fail\n")
        file.write("- Model: Random Forest Classifier\n\n")
        file.write("## Result\n\n")
        file.write(f"- Accuracy: {accuracy}\n")
        file.write(f"- Confusion matrix labels: {labels}\n")
        file.write(f"- Confusion matrix: {matrix.tolist()}\n\n")
        file.write("## Research Connection\n\n")
        file.write("This is a learning prototype. The same structure can later be adapted to PPG data, where extracted signal features are used for authentication models.\n")

    print("pipeline finished")
    print("accuracy:", accuracy)


def show_results():
    try:
        with open(RESULTS_FILE, "r") as file:
            results = json.load(file)

        print("dataset:", results["dataset"])
        print("model:", results["model"])
        print("task:", results["task"])
        print("target:", results["target"])
        print("accuracy:", results["accuracy"])
        print("confusion matrix:", results["confusion_matrix"])

    except FileNotFoundError:
        print("no results found. run the pipeline first.")


def show_report():
    try:
        with open(REPORT_FILE, "r") as file:
            print(file.read())

    except FileNotFoundError:
        print("no report found. run the pipeline first.")


def predict_students():
    data = load_data()

    x = data[["hours_studied", "sleep_hours", "attendance", "assignments_done"]]
    y = data["result"]

    model = RandomForestClassifier(random_state=42)
    model.fit(x, y)

    new_students = pd.DataFrame([
        {
            "name": "low preparation example",
            "hours_studied": 1,
            "sleep_hours": 5,
            "attendance": 55,
            "assignments_done": 1
        },
        {
            "name": "medium preparation example",
            "hours_studied": 5,
            "sleep_hours": 7,
            "attendance": 75,
            "assignments_done": 6
        },
        {
            "name": "high preparation example",
            "hours_studied": 9,
            "sleep_hours": 8,
            "attendance": 95,
            "assignments_done": 10
        }
    ])

    features = new_students[["hours_studied", "sleep_hours", "attendance", "assignments_done"]]
    predictions = model.predict(features)

    for i in range(len(new_students)):
        print(new_students.loc[i, "name"], "=>", predictions[i])


tools = {
    "run_pipeline": run_pipeline,
    "show_results": show_results,
    "show_report": show_report,
    "predict_students": predict_students,
}


def choose_tool(user_input):
    user_input = user_input.lower()

    if "run" in user_input or "train" in user_input:
        return "run_pipeline"

    if "result" in user_input or "accuracy" in user_input or "matrix" in user_input:
        return "show_results"

    if "report" in user_input or "summary" in user_input or "summarize" in user_input:
        return "show_report"

    if "predict" in user_input or "student" in user_input:
        return "predict_students"

    return None


def agent_loop():
    print("simple pipeline agent")
    print("try: run pipeline, show accuracy, show report, predict students, quit")

    while True:
        user_input = input("\nwhat should i do? ").strip()

        if user_input.lower() in ["quit", "exit"]:
            print("bye")
            break

        tool_name = choose_tool(user_input)

        if tool_name is None:
            print("i do not know that command.")
            continue

        print("chosen tool:", tool_name)
        tools[tool_name]()


if __name__ == "__main__":
    agent_loop()
