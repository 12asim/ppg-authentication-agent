#!/usr/bin/env python3
"""Standalone sequential runner for the existing Random Forest PPG pipeline."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from real_ppg import config
from real_ppg.evaluation.authentication_evaluation import run_authentication_evaluation
from real_ppg.pipeline.dataset_standardizer import standardize_dataset_from_manifest
from real_ppg.pipeline.preprocess_ppg import preprocess_dataset
from real_ppg.pipeline.standardized_pipeline import run_full_standardized_pipeline
from real_ppg.pipeline.train_pipeline import run_train_pipeline
from real_ppg.pipeline.validation_pipeline import run_validation_pipeline
from real_ppg.reports.active_experiment_report import generate_active_experiment_report
from real_ppg.reports.dataset_intake import (
    generate_dataset_intake_report,
    generate_dataset_manifest,
)
from scripts.create_three_way_split import create_three_way_split


DEFAULT_DATASET_DIR = PROJECT_ROOT / config.DATASET_DIRS[config.DATASET_ARFINA]
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / config.OUTPUTS_PRIVATE_DIR / "random_forest_standalone"
)
RANDOM_FOREST_ONLY = ["Random Forest"]


def relative_path(path: Path | str) -> str:
    path = Path(path)

    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_path(path: Path | str) -> Path:
    path = Path(path).expanduser()

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def run_quietly(function, **kwargs):
    """Run pipeline functions that print JSON while keeping this runner readable."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(**kwargs)


def fail_if_unsuccessful(step_name: str, result: dict) -> None:
    if result.get("success"):
        return

    print(f"\n{step_name} failed:")
    print(json.dumps(result, indent=2, default=str))
    raise SystemExit(1)


def print_step(title: str, result: dict, keys: list[tuple[str, str]]) -> None:
    print(f"\n{title}")

    for key, label in keys:
        value = result.get(key)
        print(f"- {label}: {value}")


def run_pipeline(
    dataset_dir: Path,
    output_dir: Path,
    split_mode: str,
    seed: int,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / config.MANIFEST_FILENAME
    intake_report_path = output_dir / config.INTAKE_REPORT_FILENAME
    standardized_dir = output_dir / config.STANDARDIZED_DIR_NAME
    preprocess_dir = output_dir / config.PREPROCESSED_DIR_NAME
    pipeline_dir = output_dir / config.PIPELINE_DIR_NAME
    split_root = output_dir / config.THREE_WAY_SPLIT_DIR_NAME
    train_dir = output_dir / config.TRAIN_PIPELINE_DIR_NAME
    validation_dir = output_dir / config.VALIDATION_PIPELINE_DIR_NAME
    authentication_dir = pipeline_dir / config.AUTHENTICATION_DIR_NAME
    experiment_report_path = output_dir / config.EXPERIMENT_REPORT_FILENAME

    intake_result = generate_dataset_intake_report(
        dataset_dir=dataset_dir,
        max_files=1000000,
        output_path=intake_report_path,
    )
    fail_if_unsuccessful("Dataset intake", intake_result)

    manifest_result = generate_dataset_manifest(
        dataset_dir=dataset_dir,
        max_files=1000000,
        output_path=manifest_path,
    )
    fail_if_unsuccessful("Dataset manifest", manifest_result)

    standardize_result = standardize_dataset_from_manifest(
        manifest_path=manifest_path,
        output_dir=standardized_dir,
    )
    fail_if_unsuccessful("Dataset standardization", standardize_result)

    preprocess_result = preprocess_dataset(
        input_dir=standardized_dir / config.DATA_DIR_NAME,
        output_dir=preprocess_dir,
    )
    fail_if_unsuccessful("Preprocessing", preprocess_result)

    pipeline_result = run_full_standardized_pipeline(
        preprocessed_dir=preprocess_dir / config.PREPROCESSED_DIR_NAME,
        output_root=pipeline_dir,
    )
    fail_if_unsuccessful("Standardized pipeline", pipeline_result)

    split_result = run_quietly(
        create_three_way_split,
        pipeline_root=pipeline_dir,
        output_root=split_root,
        mode=split_mode,
        seed=seed,
    )
    fail_if_unsuccessful("Three-way split", split_result)

    train_result = run_quietly(
        run_train_pipeline,
        split_root=split_root,
        output_dir=train_dir,
        selected_model_names=RANDOM_FOREST_ONLY,
    )
    fail_if_unsuccessful("Training pipeline", train_result)

    validation_result = run_quietly(
        run_validation_pipeline,
        split_root=split_root,
        train_output_dir=train_dir,
        output_dir=validation_dir,
    )
    fail_if_unsuccessful("Validation pipeline", validation_result)

    authentication_result = run_authentication_evaluation(
        pipeline_root=split_root,
        output_dir=authentication_dir,
        selected_model_names=RANDOM_FOREST_ONLY,
    )
    fail_if_unsuccessful("Authentication evaluation", authentication_result)

    report_result = generate_active_experiment_report(
        pipeline_root=pipeline_dir,
        preprocess_dir=preprocess_dir,
        output_path=experiment_report_path,
    )
    fail_if_unsuccessful("Experiment report", report_result)

    return {
        "dataset_intake": intake_result,
        "manifest": manifest_result,
        "standardization": standardize_result,
        "preprocessing": preprocess_result,
        "pipeline": pipeline_result,
        "split": split_result,
        "training": train_result,
        "validation": validation_result,
        "authentication": authentication_result,
        "experiment_report": report_result,
    }


def print_summary(results: dict) -> None:
    intake = results["dataset_intake"]
    standardization = results["standardization"]
    preprocessing = results["preprocessing"]
    pipeline = results["pipeline"]
    split = results["split"]
    training = results["training"]
    validation = results["validation"]
    authentication = results["authentication"]
    report = results["experiment_report"]

    print("\nRandom Forest standalone pipeline completed.")

    print_step(
        "Dataset statistics",
        {
            **intake,
            **standardization,
            **preprocessing,
            **pipeline,
        },
        [
            ("dataset_dir", "Dataset directory"),
            ("total_files", "Raw files"),
            ("possible_ppg_file_count", "PPG-like files"),
            ("standardized_file_count", "Standardized files"),
            ("processed_files", "Preprocessed files"),
            ("segment_count", "Segments"),
            ("good_segment_count", "Good segments"),
            ("rejected_segment_count", "Rejected segments"),
            ("feature_row_count", "Feature rows"),
            ("subject_count", "Subjects"),
        ],
    )

    print_step(
        "Train/test/validation sizes",
        split,
        [
            ("split_method", "Split method"),
            ("train_rows", "Train rows"),
            ("test_rows", "Test rows"),
            ("validation_rows", "Validation rows"),
            ("train_percent", "Train percent"),
            ("test_percent", "Test percent"),
            ("validation_percent", "Validation percent"),
        ],
    )

    print_step(
        "Random Forest identification accuracy",
        {
            "best_model": training.get("best_model"),
            "training_accuracy": training.get("best_train_accuracy"),
            "test_accuracy": training.get("best_test_accuracy"),
            "validation_accuracy": validation.get("validation_accuracy"),
        },
        [
            ("best_model", "Best model"),
            ("training_accuracy", "Training accuracy"),
            ("test_accuracy", "Test accuracy"),
            ("validation_accuracy", "Validation accuracy"),
        ],
    )

    print_step(
        "Authentication evaluation",
        authentication,
        [
            ("best_model", "Model"),
            ("best_EER", "Authentication EER"),
            ("best_EER_threshold", "Authentication EER threshold"),
            ("best_FAR_at_EER", "Authentication FAR at EER"),
            ("best_FRR_at_EER", "Authentication FRR at EER"),
            ("best_AUC", "Authentication AUC"),
            ("best_balanced_accuracy", "Authentication balanced accuracy"),
            ("trial_count", "Authentication trials"),
            ("limitation_level", "Limitation level"),
            ("allowed_claim", "Allowed claim"),
            ("not_allowed_claim", "Not allowed claim"),
        ],
    )

    print_step(
        "Reports and artifacts",
        {
            "experiment_report": report.get("report_path"),
            "training_report": training.get("report_path"),
            "validation_report": validation.get("validation_report_path"),
            "authentication_report": authentication.get("authentication_report_path"),
            "model_results": training.get("model_results_path"),
        },
        [
            ("experiment_report", "Experiment report"),
            ("training_report", "Training report"),
            ("validation_report", "Validation report"),
            ("authentication_report", "Authentication report"),
            ("model_results", "Model results"),
        ],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the existing PPG Random Forest workflow from raw CSV dataset "
            "through final validation without using the workflow agent."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Raw PPG dataset folder. Defaults to the configured Arfina data folder.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output folder for the standalone run.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["auto", "session", "row", "random", "sequential", "subject"],
        default="auto",
        help="Three-way split mode passed to the existing split implementation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the three-way split.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = resolve_path(args.dataset_dir)
    output_dir = resolve_path(args.output_dir)

    print(f"Dataset: {relative_path(dataset_dir)}")
    print(f"Output: {relative_path(output_dir)}")

    results = run_pipeline(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        split_mode=args.split_mode,
        seed=args.seed,
    )
    print_summary(results)


if __name__ == "__main__":
    main()
