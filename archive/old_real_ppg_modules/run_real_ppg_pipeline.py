from pathlib import Path
import subprocess
import sys


"""
run_real_ppg_pipeline.py

Purpose:
    This script runs the entire real PPG pipeline with one command.

Big picture:
    Raw PPG CSV files
    -> preprocessing
    -> segmentation
    -> quality check
    -> feature extraction
    -> baseline ML model training
    -> evaluation protocol check

Why this file exists:
    Instead of manually running 6 different scripts one by one, this file
    runs them in the correct order. This makes the workflow repeatable.

Important:
    The data and generated outputs are private/local only.
    They should stay inside data_private/ and outputs_private/.
"""


# Each dictionary represents one pipeline step.
# The "name" is printed for the user.
# The "command" is the terminal command Python will run.
STEPS = [
    {
        "name": "Preprocess raw PPG files",
        "command": [
            sys.executable,  # Uses the current Python interpreter from the venv.
            "real_ppg/preprocess_arfina_basic.py",
            "--all",
            "--no-show",
        ],
    },
    {
        "name": "Segment preprocessed PPG files",
        "command": [
            sys.executable,
            "real_ppg/segment_ppg.py",
        ],
    },
    {
        "name": "Quality check PPG segments",
        "command": [
            sys.executable,
            "real_ppg/quality_check_segments.py",
        ],
    },
    {
        "name": "Extract baseline features",
        "command": [
            sys.executable,
            "real_ppg/extract_features.py",
        ],
    },
    {
        "name": "Train baseline models",
        "command": [
            sys.executable,
            "real_ppg/train_baseline_models.py",
        ],
    },
    {
        "name": "Check evaluation protocol",
        "command": [
            sys.executable,
            "real_ppg/check_evaluation_protocol.py",
        ],
    },
]


def run_step(step):
    """
    Run one step of the pipeline.

    If the command fails, stop the whole pipeline immediately.
    This is important because later steps depend on earlier outputs.

    Example:
        If preprocessing fails, segmentation should not continue.
    """
    print("=" * 80)
    print(step["name"])
    print("=" * 80)

    result = subprocess.run(step["command"])

    if result.returncode != 0:
        raise RuntimeError(f"Step failed: {step['name']}")

    print()


def main():
    """
    Run all pipeline steps in order.
    """
    for step in STEPS:
        run_step(step)

    print("=" * 80)
    print("Pipeline completed successfully.")
    print("=" * 80)

    print()
    print("Main outputs:")
    print("- outputs_private/real_ppg/preprocessing_summary.csv")
    print("- outputs_private/real_ppg_segments/segment_summary.csv")
    print("- outputs_private/real_ppg_quality/quality_summary.csv")
    print("- outputs_private/real_ppg_features/ppg_segment_features.csv")
    print("- outputs_private/real_ppg_models/baseline_model_report.md")
    print("- outputs_private/real_ppg_protocol/evaluation_protocol_report.md")


if __name__ == "__main__":
    main()