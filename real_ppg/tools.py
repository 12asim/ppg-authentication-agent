from pathlib import Path
import json
import os
import contextlib
import io
import re
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent


try:
    from real_ppg.vital_signs import extract_vital_signs
except ImportError:
    from vital_signs import extract_vital_signs

try:
    from real_ppg.authentication_evaluation import run_authentication_evaluation
except ImportError:
    from authentication_evaluation import run_authentication_evaluation

try:
    from scripts.create_three_way_split import create_three_way_split
except ImportError:
    from create_three_way_split import create_three_way_split

try:
    from real_ppg.train_pipeline import run_train_pipeline
except ImportError:
    from train_pipeline import run_train_pipeline

try:
    from real_ppg.validation_pipeline import run_validation_pipeline
except ImportError:
    from validation_pipeline import run_validation_pipeline

def load_env_file_for_tools():
    env_path = PROJECT_ROOT / ".env"

    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(
            key.strip(),
            value.strip().strip('"').strip("'"),
        )


def run_command(command):
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    return {
        "success": result.returncode == 0,
        "command": " ".join(command),
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def relative_path(path):
    path = Path(path)

    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def safe_dataset_name(value):
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value)
    value = value.strip("_")
    return value or "active_dataset"


def get_active_dataset_dir():
    load_env_file_for_tools()

    raw_path = os.getenv(
        "ACTIVE_DATASET_DIR",
        "data_private/arfina_processed/data",
    )

    path = Path(raw_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


def get_active_dataset_name():
    dataset_dir = get_active_dataset_dir()

    if dataset_dir.name.lower() == "data" and dataset_dir.parent.name:
        return safe_dataset_name(f"{dataset_dir.parent.name}_data")

    return safe_dataset_name(dataset_dir.name)


def get_active_run_dir():
    return PROJECT_ROOT / "outputs_private" / "active_runs" / get_active_dataset_name()


def inspect_active_dataset():
    try:
        from real_ppg import dataset_intake
    except ModuleNotFoundError:
        import dataset_intake

    return dataset_intake.inspect_dataset_folder(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
    )


def check_active_dataset_compatibility():
    result = inspect_active_dataset()

    if not result.get("success"):
        return result

    compatibility = result.get("compatibility")
    compatible = compatibility == "yes"

    return {
        "success": True,
        "compatible": compatible,
        "dataset_dir": result.get("dataset_dir"),
        "compatibility": compatibility,
        "compatibility_reasons": result.get("compatibility_reasons"),
        "recommended_next_step": result.get("recommended_next_step"),
        "total_files": result.get("total_files"),
        "supported_files": result.get("supported_files"),
        "possible_ppg_file_count": result.get("possible_ppg_file_count"),
        "subject_count": result.get("subject_count"),
        "subject_ids_preview": result.get("subject_ids_preview"),
        "session_ids": result.get("session_ids"),
        "sampling_rate_hz_mean": result.get("sampling_rate_hz_mean"),
        "duration_seconds_mean": result.get("duration_seconds_mean"),
    }


def generate_active_dataset_intake_report():
    try:
        from real_ppg import dataset_intake
    except ModuleNotFoundError:
        import dataset_intake

    active_run_dir = get_active_run_dir()
    active_run_dir.mkdir(parents=True, exist_ok=True)

    return dataset_intake.generate_dataset_intake_report(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
        output_path=active_run_dir / "intake_report.md",
    )


def generate_active_dataset_manifest():
    try:
        from real_ppg import dataset_intake
    except ModuleNotFoundError:
        import dataset_intake

    active_run_dir = get_active_run_dir()
    active_run_dir.mkdir(parents=True, exist_ok=True)

    return dataset_intake.generate_dataset_manifest(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
        output_path=active_run_dir / "manifest.csv",
    )


def standardize_active_dataset():
    try:
        from real_ppg import dataset_intake
        from real_ppg import dataset_standardizer
    except ModuleNotFoundError:
        import dataset_intake
        import dataset_standardizer

    active_run_dir = get_active_run_dir()
    active_run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = active_run_dir / "manifest.csv"

    manifest_result = dataset_intake.generate_dataset_manifest(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
        output_path=manifest_path,
    )

    if not manifest_result.get("success"):
        return manifest_result

    return dataset_standardizer.standardize_dataset_from_manifest(
        manifest_path=manifest_path,
        output_dir=active_run_dir / "standardized",
    )


def preprocess_standardized_active_dataset():
    standardize_result = standardize_active_dataset()

    if not standardize_result.get("success"):
        return standardize_result

    active_run_dir = get_active_run_dir()
    standardized_data_dir = standardize_result["output_data_dir"]
    preprocessing_output_dir = relative_path(active_run_dir / "preprocessed")

    command_result = run_command([
        sys.executable,
        "real_ppg/preprocess_ppg.py",
        "--input-dir",
        standardized_data_dir,
        "--output-dir",
        preprocessing_output_dir,
        "--all",
        "--no-show",
    ])

    return {
        "success": command_result.get("success"),
        "message": (
            "Standardized active dataset preprocessing completed."
            if command_result.get("success")
            else "Standardized active dataset preprocessing failed."
        ),
        "standardized_data_dir": standardized_data_dir,
        "preprocessing_output_dir": preprocessing_output_dir,
        "manifest_path": relative_path(active_run_dir / "manifest.csv"),
        "standardized_file_count": standardize_result.get("standardized_file_count"),
        "failed_file_count": standardize_result.get("failed_file_count"),
        "subject_count": standardize_result.get("subject_count"),
        "command": command_result.get("command"),
        "stdout": command_result.get("stdout"),
        "stderr": command_result.get("stderr"),
    }


def run_standardized_active_full_pipeline():
    preprocess_result = preprocess_standardized_active_dataset()

    if not preprocess_result.get("success"):
        return preprocess_result

    active_run_dir = get_active_run_dir()
    preprocessed_dir = str(Path(preprocess_result["preprocessing_output_dir"]) / "preprocessed")
    output_root = relative_path(active_run_dir / "pipeline")

    command_result = run_command([
        sys.executable,
        "real_ppg/standardized_pipeline.py",
        "full",
        "--preprocessed-dir",
        preprocessed_dir,
        "--output-root",
        output_root,
    ])

    parsed = parse_stdout_json(command_result)

    return {
        "success": command_result.get("success") and parsed.get("success", False),
        "message": (
            "Standardized active full pipeline completed."
            if command_result.get("success")
            else "Standardized active full pipeline failed."
        ),
        "preprocessing_output_dir": preprocess_result.get("preprocessing_output_dir"),
        "pipeline_output_root": output_root,
        "command": command_result.get("command"),
        "stdout": command_result.get("stdout"),
        "stderr": command_result.get("stderr"),
        **parsed,
    }



def extract_active_vital_signs():
    active_run_dir = get_active_run_dir()
    pipeline_root = active_run_dir / "pipeline"

    feature_table_path = pipeline_root / "ppg_segment_features.csv"

    if not feature_table_path.exists():
        return {
            "success": False,
            "message": "Missing ppg_segment_features.csv. Run the full active pipeline before extracting vital signs.",
            "pipeline_root": relative_path(pipeline_root),
            "expected_feature_table": relative_path(feature_table_path),
        }

    result = extract_vital_signs(
        pipeline_root=pipeline_root,
        default_fs=14.0,
    )

    return result



def evaluate_active_authentication():
    active_run_dir = get_active_run_dir()
    pipeline_root = active_run_dir / "pipeline"

    train_features_path = pipeline_root / "splits" / "train_features.csv"
    test_features_path = pipeline_root / "splits" / "test_features.csv"

    if not train_features_path.exists() or not test_features_path.exists():
        return {
            "success": False,
            "message": "Missing train/test feature split. Run the full active pipeline before authentication evaluation.",
            "train_features_path": relative_path(train_features_path),
            "test_features_path": relative_path(test_features_path),
        }

    result = run_authentication_evaluation(
        pipeline_root=pipeline_root,
    )

    return result



def set_active_dataset(dataset_name):
    dataset_options = {
        "arfina": "data_private/arfina_processed/data",
        "seeing_red": "data_private/seeing_red_agent_ready/data",
    }

    normalized_name = str(dataset_name).strip().lower().replace("-", "_").replace(" ", "_")

    if normalized_name not in dataset_options:
        return {
            "success": False,
            "message": f"Unknown dataset '{dataset_name}'. Available datasets: arfina, seeing_red.",
            "available_datasets": sorted(dataset_options.keys()),
        }

    dataset_path = dataset_options[normalized_name]
    os.environ["ACTIVE_DATASET_DIR"] = dataset_path

    env_path = Path(".env")
    lines = []
    if env_path.exists():
        lines = env_path.read_text().splitlines()

    updated_lines = []
    replaced = False

    for line in lines:
        if line.startswith("ACTIVE_DATASET_DIR="):
            updated_lines.append(f"ACTIVE_DATASET_DIR={dataset_path}")
            replaced = True
        else:
            updated_lines.append(line)

    if not replaced:
        updated_lines.append(f"ACTIVE_DATASET_DIR={dataset_path}")

    env_path.write_text("\n".join(updated_lines).rstrip() + "\n")

    return {
        "success": True,
        "message": f"Active dataset set to {normalized_name}: {dataset_path}",
        "dataset_name": normalized_name,
        "active_dataset_dir": dataset_path,
    }


def use_arfina_dataset():
    return set_active_dataset("arfina")


def use_seeing_red_dataset():
    return set_active_dataset("seeing_red")


def create_active_three_way_split():
    active_run_dir = get_active_run_dir()
    pipeline_root = active_run_dir / "pipeline"
    output_root = active_run_dir / "pipeline_60_20_20"

    feature_table_path = pipeline_root / "ppg_segment_features.csv"

    if not feature_table_path.exists():
        return {
            "success": False,
            "message": "Missing ppg_segment_features.csv. Run the full active pipeline before creating the 60/20/20 split.",
            "pipeline_root": relative_path(pipeline_root),
            "expected_feature_table": relative_path(feature_table_path),
        }

    with contextlib.redirect_stdout(io.StringIO()):
        result = create_three_way_split(
            pipeline_root=pipeline_root,
            output_root=output_root,
            mode="auto",
            seed=42,
        )

    if result.get("success"):
        result["message"] = (
            "60/20/20 split completed. "
            f"Train: {result.get('train_rows')} rows ({result.get('train_percent')}), "
            f"test: {result.get('test_rows')} rows ({result.get('test_percent')}), "
            f"validation: {result.get('validation_rows')} rows ({result.get('validation_percent')})."
        )

    return result


def run_active_train_pipeline():
    active_run_dir = get_active_run_dir()
    split_root = active_run_dir / "pipeline_60_20_20"
    output_dir = active_run_dir / "train_pipeline"

    train_features_path = split_root / "splits" / "train_features.csv"
    test_features_path = split_root / "splits" / "test_features.csv"

    if not train_features_path.exists() or not test_features_path.exists():
        return {
            "success": False,
            "message": "Missing 60/20/20 train/test splits. Run three-way-split before the train pipeline.",
            "train_features_path": relative_path(train_features_path),
            "test_features_path": relative_path(test_features_path),
        }

    with contextlib.redirect_stdout(io.StringIO()):
        result = run_train_pipeline(
            split_root=split_root,
            output_dir=output_dir,
        )

    if result.get("success"):
        result["message"] = (
            "Training pipeline completed. "
            f"Best model: {result.get('best_model')}. "
            f"Train accuracy: {result.get('best_train_accuracy')}. "
            f"Test accuracy: {result.get('best_test_accuracy')}."
        )

    return result


def run_active_validation_pipeline():
    active_run_dir = get_active_run_dir()
    split_root = active_run_dir / "pipeline_60_20_20"
    train_output_dir = active_run_dir / "train_pipeline"
    output_dir = active_run_dir / "validation_pipeline"

    validation_features_path = split_root / "splits" / "validation_features.csv"
    best_model_path = train_output_dir / "best_model.joblib"
    feature_schema_path = train_output_dir / "feature_schema.json"

    if not validation_features_path.exists():
        return {
            "success": False,
            "message": "Missing validation split. Run three-way-split before the validation pipeline.",
            "validation_features_path": relative_path(validation_features_path),
        }

    if not best_model_path.exists() or not feature_schema_path.exists():
        return {
            "success": False,
            "message": "Missing trained model artifacts. Run train-pipeline before validation-pipeline.",
            "best_model_path": relative_path(best_model_path),
            "feature_schema_path": relative_path(feature_schema_path),
        }

    with contextlib.redirect_stdout(io.StringIO()):
        result = run_validation_pipeline(
            split_root=split_root,
            train_output_dir=train_output_dir,
            output_dir=output_dir,
        )

    if result.get("success"):
        result["message"] = (
            "Validation pipeline completed. "
            f"Best model: {result.get('best_model_name')}. "
            f"Validation accuracy: {result.get('validation_accuracy')}."
        )

    return result


def generate_active_experiment_report():
    active_run_dir = get_active_run_dir()

    command_result = run_command([
        sys.executable,
        "real_ppg/active_experiment_report.py",
        "--pipeline-root",
        relative_path(active_run_dir / "pipeline"),
        "--preprocess-dir",
        relative_path(active_run_dir / "preprocessed"),
        "--output-path",
        relative_path(active_run_dir / "experiment_report.md"),
    ])

    parsed = parse_stdout_json(command_result)

    return {
        "success": command_result.get("success") and parsed.get("success", False),
        "message": (
            "Active dataset experiment report generated."
            if command_result.get("success")
            else "Active dataset experiment report failed."
        ),
        "command": command_result.get("command"),
        "stdout": command_result.get("stdout"),
        "stderr": command_result.get("stderr"),
        **parsed,
    }


def check_evaluation_protocol():
    return run_command([
        sys.executable,
        "real_ppg/check_evaluation_protocol.py",
    ])


def parse_stdout_json(command_result):
    try:
        return json.loads(command_result.get("stdout", "{}"))
    except Exception:
        return {}


def expected_outputs():
    active_run_dir = get_active_run_dir()

    return {
        "intake_report": active_run_dir / "intake_report.md",
        "manifest": active_run_dir / "manifest.csv",
        "standardized_data": active_run_dir / "standardized",
        "preprocessing_output": active_run_dir / "preprocessed",
        "pipeline_output": active_run_dir / "pipeline",
        "vital_signs_by_segment": active_run_dir / "pipeline" / "vital_signs" / "vital_signs_by_segment.csv",
        "vital_signs_summary_by_subject": active_run_dir / "pipeline" / "vital_signs" / "vital_signs_summary_by_subject.csv",
        "vital_signs_report": active_run_dir / "pipeline" / "vital_signs" / "vital_signs_report.md",
        "authentication_trials": active_run_dir / "pipeline" / "authentication" / "authentication_trials.csv",
        "authentication_thresholds": active_run_dir / "pipeline" / "authentication" / "authentication_thresholds.csv",
        "authentication_metrics": active_run_dir / "pipeline" / "authentication" / "authentication_metrics.csv",
        "authentication_report": active_run_dir / "pipeline" / "authentication" / "authentication_report.md",
        "authentication_limitation_report": active_run_dir / "pipeline" / "authentication" / "authentication_limitation_report.md",
        "active_experiment_report": active_run_dir / "experiment_report.md",
        "protocol_report": PROJECT_ROOT / "outputs_private" / "real_ppg_protocol" / "evaluation_protocol_report.md",
    }


def list_expected_outputs():
    outputs = {}

    for name, path in expected_outputs().items():
        outputs[name] = {
            "path": relative_path(path),
            "exists": Path(path).exists(),
        }

    return {
        "success": True,
        "outputs": outputs,
    }


def get_pipeline_status():
    compatibility = check_active_dataset_compatibility()
    output_status = list_expected_outputs()
    outputs = output_status["outputs"]

    completed_steps = []
    missing_steps = []

    step_map = {
        "intake_report": "active dataset intake report",
        "manifest": "active dataset manifest",
        "standardized_data": "standardization",
        "preprocessing_output": "preprocessing",
        "pipeline_output": "full active pipeline",
        "vital_signs_by_segment": "vital signs by segment",
        "vital_signs_summary_by_subject": "vital signs summary by subject",
        "vital_signs_report": "vital signs report",
        "authentication_trials": "authentication trials",
        "authentication_thresholds": "authentication thresholds",
        "authentication_metrics": "authentication metrics",
        "authentication_report": "authentication report",
        "authentication_limitation_report": "authentication limitation report",
        "active_experiment_report": "active experiment report",
        "protocol_report": "evaluation protocol check",
    }

    for output_name, step_name in step_map.items():
        if outputs[output_name]["exists"]:
            completed_steps.append(step_name)
        else:
            missing_steps.append(step_name)

    return {
        "success": True,
        "data_available": compatibility.get("compatible", False),
        "file_count": compatibility.get("possible_ppg_file_count", 0),
        "compatibility": compatibility.get("compatibility"),
        "completed_steps": completed_steps,
        "missing_steps": missing_steps,
        "outputs": outputs,
    }


def recommend_next_step():
    status = get_pipeline_status()

    if not status.get("data_available"):
        recommendation = "Inspect the active dataset and confirm it is compatible before running the pipeline."
    elif "full active pipeline" in status["missing_steps"]:
        recommendation = "Run the full active dataset workflow."
    elif "vital signs report" in status["missing_steps"]:
        recommendation = "Extract vital signs from the active PPG pipeline outputs."
    elif "authentication report" in status["missing_steps"]:
        recommendation = "Run authentication-style evaluation and generate FAR, FRR, EER, and limitation reports."
    elif "active experiment report" in status["missing_steps"]:
        recommendation = "Generate the active experiment report."
    elif "evaluation protocol check" in status["missing_steps"]:
        recommendation = "Check whether the evaluation protocol is trustworthy or only a sanity check."
    else:
        recommendation = "The active dataset workflow is complete. Next research step: improve the evaluation protocol or agent autonomy."

    status["recommendation"] = recommendation
    return status


if __name__ == "__main__":
    print("Active PPG agent tools:")
    for name in [
        "inspect_active_dataset",
        "check_active_dataset_compatibility",
        "generate_active_dataset_intake_report",
        "generate_active_dataset_manifest",
        "standardize_active_dataset",
        "preprocess_standardized_active_dataset",
        "run_standardized_active_full_pipeline",
        "extract_active_vital_signs",
        "evaluate_active_authentication",
        "generate_active_experiment_report",
        "check_evaluation_protocol",
        "list_expected_outputs",
        "get_pipeline_status",
        "recommend_next_step",
    ]:
        print(f"- {name}")
