import sys
from pathlib import Path

try:
    from real_ppg import config
    from real_ppg.tools.tools_common import (
        PROJECT_ROOT,
        get_active_run_dir,
        make_tool_result,
        parse_stdout_json,
        relative_path,
        run_command,
        selected_artifacts,
        selected_values,
    )
    from real_ppg.tools.tools_dataset import check_active_dataset_compatibility
except ModuleNotFoundError:
    import config
    from tools_common import (
        PROJECT_ROOT,
        get_active_run_dir,
        make_tool_result,
        parse_stdout_json,
        relative_path,
        run_command,
        selected_artifacts,
        selected_values,
    )
    from tools_dataset import check_active_dataset_compatibility


def generate_active_experiment_report():
    active_run_dir = get_active_run_dir()

    command_result = run_command([
        sys.executable,
        "-m",
        "real_ppg.reports.active_experiment_report",
        "--pipeline-root",
        relative_path(active_run_dir / config.PIPELINE_DIR_NAME),
        "--preprocess-dir",
        relative_path(active_run_dir / config.PREPROCESSED_DIR_NAME),
        "--output-path",
        relative_path(active_run_dir / config.EXPERIMENT_REPORT_FILENAME),
    ])

    parsed = parse_stdout_json(command_result)

    raw = {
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

    return make_tool_result(
        raw,
        title="Active Experiment Report",
        metrics=selected_values(
            raw,
            [
                ("processed_files", "Processed Files"),
                ("failed_preprocess_files", "Failed Preprocess Files"),
                ("segment_count", "Segments"),
                ("good_segment_count", "Good Segments"),
                ("rejected_segment_count", "Rejected Segments"),
                ("feature_row_count", "Feature Rows"),
                ("subject_count", "Subjects"),
                ("session_count", "Sessions"),
                ("session_ids", "Session IDs"),
                ("best_model", "Best Model"),
                ("best_accuracy", "Official Test Accuracy"),
                ("validation_accuracy", "Final Validation Accuracy"),
                ("train_rows", "Train Rows"),
                ("test_rows", "Test Rows"),
                ("validation_rows", "Validation Rows"),
            ],
        ),
        artifacts=selected_artifacts(
            raw,
            [
                ("report_path", "Report"),
                ("pipeline_root", "Pipeline"),
                ("preprocess_dir", "Preprocessing"),
                ("train_features_path", "Train Features"),
                ("test_features_path", "Test Features"),
                ("validation_features_path", "Validation Features"),
            ],
        ),
    )


def expected_outputs():
    active_run_dir = get_active_run_dir()
    split_root = active_run_dir / config.THREE_WAY_SPLIT_DIR_NAME
    train_pipeline_dir = active_run_dir / config.TRAIN_PIPELINE_DIR_NAME
    validation_pipeline_dir = active_run_dir / config.VALIDATION_PIPELINE_DIR_NAME

    return {
        "intake_report": active_run_dir / config.INTAKE_REPORT_FILENAME,
        "manifest": active_run_dir / config.MANIFEST_FILENAME,
        "standardized_data": active_run_dir / config.STANDARDIZED_DIR_NAME,
        "preprocessing_output": active_run_dir / config.PREPROCESSED_DIR_NAME,
        "pipeline_output": active_run_dir / config.PIPELINE_DIR_NAME / config.PPG_SEGMENT_FEATURES_FILENAME,
        "validation_split": split_root / config.SPLITS_DIR_NAME / config.VALIDATION_FEATURES_FILENAME,
        "train_best_model": train_pipeline_dir / config.BEST_MODEL_FILENAME,
        "train_model_results": train_pipeline_dir / config.MODEL_RESULTS_FILENAME,
        "train_feature_schema": train_pipeline_dir / config.FEATURE_SCHEMA_FILENAME,
        "validation_predictions": validation_pipeline_dir / "validation_predictions.csv",
        "validation_report": validation_pipeline_dir / config.VALIDATION_PIPELINE_REPORT_FILENAME,
        "vital_signs_by_segment": active_run_dir / config.PIPELINE_DIR_NAME / config.VITAL_SIGNS_DIR_NAME / config.VITAL_SIGNS_BY_SEGMENT_FILENAME,
        "vital_signs_summary_by_subject": active_run_dir / config.PIPELINE_DIR_NAME / config.VITAL_SIGNS_DIR_NAME / config.VITAL_SIGNS_SUMMARY_BY_SUBJECT_FILENAME,
        "vital_signs_report": active_run_dir / config.PIPELINE_DIR_NAME / config.VITAL_SIGNS_DIR_NAME / config.VITAL_SIGNS_REPORT_FILENAME,
        "authentication_trials": active_run_dir / config.PIPELINE_DIR_NAME / config.AUTHENTICATION_DIR_NAME / config.AUTHENTICATION_TRIALS_FILENAME,
        "authentication_thresholds": active_run_dir / config.PIPELINE_DIR_NAME / config.AUTHENTICATION_DIR_NAME / config.AUTHENTICATION_THRESHOLDS_FILENAME,
        "authentication_metrics": active_run_dir / config.PIPELINE_DIR_NAME / config.AUTHENTICATION_DIR_NAME / config.AUTHENTICATION_METRICS_FILENAME,
        "authentication_report": active_run_dir / config.PIPELINE_DIR_NAME / config.AUTHENTICATION_DIR_NAME / config.AUTHENTICATION_REPORT_FILENAME,
        "authentication_limitation_report": active_run_dir / config.PIPELINE_DIR_NAME / config.AUTHENTICATION_DIR_NAME / config.AUTHENTICATION_LIMITATION_REPORT_FILENAME,
        "active_experiment_report": active_run_dir / config.EXPERIMENT_REPORT_FILENAME,
        "protocol_report": PROJECT_ROOT / config.OUTPUTS_PRIVATE_DIR / "real_ppg_protocol" / "evaluation_protocol_report.md",
    }


def list_expected_outputs():
    outputs = {}

    for name, path in expected_outputs().items():
        outputs[name] = {
            "path": relative_path(path),
            "exists": Path(path).exists(),
        }

    raw = {
        "success": True,
        "outputs": outputs,
    }

    existing = [name for name, info in outputs.items() if info.get("exists")]
    missing = [name for name, info in outputs.items() if not info.get("exists")]

    return make_tool_result(
        raw,
        title="Expected Outputs",
        metrics={
            "Existing Outputs": len(existing),
            "Missing Outputs": len(missing),
            "Existing": existing,
            "Missing": missing,
        },
        artifacts={
            "Existing Files": [info["path"] for info in outputs.values() if info.get("exists")],
            "Missing Files": [info["path"] for info in outputs.values() if not info.get("exists")],
        },
    )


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
        "validation_split": "60/20/20 split",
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

    grouped_steps = {
        "training pipeline": [
            "train_best_model",
            "train_model_results",
            "train_feature_schema",
        ],
        "validation pipeline": [
            "validation_predictions",
            "validation_report",
        ],
    }

    for step_name, output_names in grouped_steps.items():
        if all(outputs[output_name]["exists"] for output_name in output_names):
            completed_steps.append(step_name)
        else:
            missing_steps.append(step_name)

    raw = {
        "success": True,
        "data_available": compatibility.get("compatible", False),
        "file_count": compatibility.get("possible_ppg_file_count", 0),
        "compatibility": compatibility.get("compatibility"),
        "completed_steps": completed_steps,
        "missing_steps": missing_steps,
        "outputs": outputs,
    }

    return make_tool_result(
        raw,
        title="Pipeline Status",
        metrics={
            "Data Available": raw.get("data_available"),
            "Compatibility": raw.get("compatibility"),
            "PPG Files": raw.get("file_count"),
            "Completed Steps": len(completed_steps),
            "Missing Steps": len(missing_steps),
            "Completed": completed_steps,
            "Missing": missing_steps,
        },
    )


def recommend_next_step():
    status = get_pipeline_status()

    if not status.get("data_available"):
        recommendation = "Inspect the active dataset and confirm it is compatible before running the pipeline."
    elif "full active pipeline" in status["missing_steps"]:
        recommendation = "Run the full active dataset workflow."
    elif "60/20/20 split" in status["missing_steps"]:
        recommendation = "Create the 60/20/20 split before model training."
    elif "training pipeline" in status["missing_steps"]:
        recommendation = "Run the dedicated training pipeline."
    elif "validation pipeline" in status["missing_steps"]:
        recommendation = "Run the dedicated validation pipeline."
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

    raw = status.raw
    raw["recommendation"] = recommendation

    return make_tool_result(
        raw,
        title="Recommended Next Step",
        metrics={
            "Data Available": raw.get("data_available"),
            "Compatibility": raw.get("compatibility"),
            "PPG Files": raw.get("file_count"),
            "Completed Steps": len(raw.get("completed_steps", [])),
            "Missing Steps": len(raw.get("missing_steps", [])),
        },
        recommendations=[recommendation],
    )
