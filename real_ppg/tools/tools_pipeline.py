from pathlib import Path
import contextlib
import io
import sys

try:
    from scripts.create_three_way_split import create_three_way_split
except ImportError:
    from create_three_way_split import create_three_way_split

try:
    from real_ppg.pipeline.train_pipeline import run_train_pipeline
except ImportError:
    from train_pipeline import run_train_pipeline

try:
    from real_ppg.pipeline.validation_pipeline import run_validation_pipeline
except ImportError:
    from validation_pipeline import run_validation_pipeline

try:
    from real_ppg import config
    from real_ppg.tools.tools_common import (
        get_active_run_dir,
        make_tool_result,
        parse_stdout_json,
        relative_path,
        run_command,
        selected_artifacts,
        selected_values,
    )
    from real_ppg.tools.tools_dataset import standardize_active_dataset
except ModuleNotFoundError:
    import config
    from tools_common import (
        get_active_run_dir,
        make_tool_result,
        parse_stdout_json,
        relative_path,
        run_command,
        selected_artifacts,
        selected_values,
    )
    from tools_dataset import standardize_active_dataset


def preprocess_standardized_active_dataset():
    standardize_result = standardize_active_dataset()

    if not standardize_result.get("success"):
        return standardize_result

    active_run_dir = get_active_run_dir()
    standardized_data_dir = standardize_result["output_data_dir"]
    preprocessing_output_dir = relative_path(active_run_dir / config.PREPROCESSED_DIR_NAME)

    command_result = run_command([
        sys.executable,
        "real_ppg/pipeline/preprocess_ppg.py",
        "--input-dir",
        standardized_data_dir,
        "--output-dir",
        preprocessing_output_dir,
        "--all",
        "--no-show",
    ])

    raw = {
        "success": command_result.get("success"),
        "message": (
            "Standardized active dataset preprocessing completed."
            if command_result.get("success")
            else "Standardized active dataset preprocessing failed."
        ),
        "standardized_data_dir": standardized_data_dir,
        "preprocessing_output_dir": preprocessing_output_dir,
        "manifest_path": relative_path(active_run_dir / config.MANIFEST_FILENAME),
        "standardized_file_count": standardize_result.get("standardized_file_count"),
        "failed_file_count": standardize_result.get("failed_file_count"),
        "subject_count": standardize_result.get("subject_count"),
        "command": command_result.get("command"),
        "stdout": command_result.get("stdout"),
        "stderr": command_result.get("stderr"),
    }

    return make_tool_result(
        raw,
        title="Active Dataset Preprocessing",
        metrics=selected_values(
            raw,
            [
                ("standardized_file_count", "Standardized Files"),
                ("failed_file_count", "Failed Files"),
                ("subject_count", "Subjects"),
            ],
        ),
        artifacts=selected_artifacts(
            raw,
            [
                ("standardized_data_dir", "Standardized Data"),
                ("preprocessing_output_dir", "Preprocessing Output"),
                ("manifest_path", "Manifest"),
            ],
        ),
    )


def run_standardized_active_full_pipeline():
    preprocess_result = preprocess_standardized_active_dataset()

    if not preprocess_result.get("success"):
        return preprocess_result

    active_run_dir = get_active_run_dir()
    preprocessed_dir = str(Path(preprocess_result["preprocessing_output_dir"]) / config.PREPROCESSED_DIR_NAME)
    output_root = relative_path(active_run_dir / config.PIPELINE_DIR_NAME)

    command_result = run_command([
        sys.executable,
        "real_ppg/pipeline/standardized_pipeline.py",
        "full",
        "--preprocessed-dir",
        preprocessed_dir,
        "--output-root",
        output_root,
    ])

    parsed = parse_stdout_json(command_result)

    raw = {
        "success": command_result.get("success") and parsed.get("success", False),
        "message": parsed.get("message") if parsed.get("success") else (
            "Standardized active full pipeline failed."
        ),
        "preprocessing_output_dir": preprocess_result.get("preprocessing_output_dir"),
        "pipeline_output_root": output_root,
        "command": command_result.get("command"),
        "stdout": command_result.get("stdout"),
        "stderr": command_result.get("stderr"),
        **parsed,
    }

    return make_tool_result(
        raw,
        title="Active Full Pipeline",
        metrics=selected_values(
            raw,
            [
                ("segment_count", "Segments"),
                ("good_segment_count", "Good Segments"),
                ("rejected_segment_count", "Rejected Segments"),
                ("feature_row_count", "Feature Rows"),
                ("subject_count", "Subjects"),
            ],
        ),
        artifacts=selected_artifacts(
            raw,
            [
                ("preprocessing_output_dir", "Preprocessing Output"),
                ("pipeline_output_root", "Pipeline Output"),
                ("features_path", "Feature Table"),
            ],
        ),
    )


def create_active_three_way_split():
    active_run_dir = get_active_run_dir()
    pipeline_root = active_run_dir / config.PIPELINE_DIR_NAME
    output_root = active_run_dir / config.THREE_WAY_SPLIT_DIR_NAME

    feature_table_path = pipeline_root / config.PPG_SEGMENT_FEATURES_FILENAME

    if not feature_table_path.exists():
        raw = {
            "success": False,
            "message": f"Missing {config.PPG_SEGMENT_FEATURES_FILENAME}. Run the full active pipeline before creating the 60/20/20 split.",
            "pipeline_root": relative_path(pipeline_root),
            "expected_feature_table": relative_path(feature_table_path),
        }
        return make_tool_result(
            raw,
            title="Active Three-Way Split",
            artifacts=selected_artifacts(raw, [("pipeline_root", "Pipeline"), ("expected_feature_table", "Expected Feature Table")]),
            recommendations=[raw.get("message")],
        )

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

    return make_tool_result(
        result,
        title="Active Three-Way Split",
        metrics=selected_values(
            result,
            [
                ("split_method", "Split Method"),
                ("total_rows", "Rows"),
                ("train_rows", "Train Rows"),
                ("test_rows", "Test Rows"),
                ("validation_rows", "Validation Rows"),
                ("train_percent", "Train Percent"),
                ("test_percent", "Test Percent"),
                ("validation_percent", "Validation Percent"),
            ],
        ),
        artifacts=selected_artifacts(
            result,
            [
                ("feature_path", "Feature Table"),
                ("output_root", "Output"),
                ("train_path", "Train"),
                ("test_path", "Test"),
                ("validation_path", "Validation"),
                ("report_path", "Report"),
            ],
        ),
    )


def run_active_train_pipeline():
    active_run_dir = get_active_run_dir()
    split_root = active_run_dir / config.THREE_WAY_SPLIT_DIR_NAME
    output_dir = active_run_dir / config.TRAIN_PIPELINE_DIR_NAME

    train_features_path = split_root / config.SPLITS_DIR_NAME / config.TRAIN_FEATURES_FILENAME
    test_features_path = split_root / config.SPLITS_DIR_NAME / config.TEST_FEATURES_FILENAME

    if not train_features_path.exists() or not test_features_path.exists():
        raw = {
            "success": False,
            "message": "Missing 60/20/20 train/test splits. Run three-way-split before the train pipeline.",
            "train_features_path": relative_path(train_features_path),
            "test_features_path": relative_path(test_features_path),
        }
        return make_tool_result(
            raw,
            title="Active Training Pipeline",
            artifacts=selected_artifacts(raw, [("train_features_path", "Train Features"), ("test_features_path", "Test Features")]),
            recommendations=[raw.get("message")],
        )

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

    return make_tool_result(
        result,
        title="Active Training Pipeline",
        metrics=selected_values(
            result,
            [
                ("train_rows", "Train Rows"),
                ("test_rows", "Test Rows"),
                ("feature_count", "Features"),
                ("model_count", "Models"),
                ("best_model", "Best Model"),
                ("best_train_accuracy", "Best Train Accuracy"),
                ("best_test_accuracy", "Best Test Accuracy"),
                ("best_generalization_gap", "Best Generalization Gap"),
            ],
        ),
        artifacts=selected_artifacts(
            result,
            [
                ("output_dir", "Output"),
                ("best_model_path", "Best Model"),
                ("all_models_path", "All Models"),
                ("feature_schema_path", "Feature Schema"),
                ("model_results_path", "Model Results"),
                ("test_predictions_path", "Test Predictions"),
                ("report_path", "Report"),
                ("confusion_matrix_path", "Confusion Matrix"),
            ],
        ),
    )


def run_active_validation_pipeline():
    active_run_dir = get_active_run_dir()
    split_root = active_run_dir / config.THREE_WAY_SPLIT_DIR_NAME
    train_output_dir = active_run_dir / config.TRAIN_PIPELINE_DIR_NAME
    output_dir = active_run_dir / config.VALIDATION_PIPELINE_DIR_NAME

    validation_features_path = split_root / config.SPLITS_DIR_NAME / config.VALIDATION_FEATURES_FILENAME
    best_model_path = train_output_dir / config.BEST_MODEL_FILENAME
    feature_schema_path = train_output_dir / config.FEATURE_SCHEMA_FILENAME

    if not validation_features_path.exists():
        raw = {
            "success": False,
            "message": "Missing validation split. Run three-way-split before the validation pipeline.",
            "validation_features_path": relative_path(validation_features_path),
        }
        return make_tool_result(
            raw,
            title="Active Validation Pipeline",
            artifacts=selected_artifacts(raw, [("validation_features_path", "Validation Features")]),
            recommendations=[raw.get("message")],
        )

    if not best_model_path.exists() or not feature_schema_path.exists():
        raw = {
            "success": False,
            "message": "Missing trained model artifacts. Run train-pipeline before validation-pipeline.",
            "best_model_path": relative_path(best_model_path),
            "feature_schema_path": relative_path(feature_schema_path),
        }
        return make_tool_result(
            raw,
            title="Active Validation Pipeline",
            artifacts=selected_artifacts(raw, [("best_model_path", "Best Model"), ("feature_schema_path", "Feature Schema")]),
            recommendations=[raw.get("message")],
        )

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

    return make_tool_result(
        result,
        title="Active Validation Pipeline",
        metrics=selected_values(
            result,
            [
                ("validation_rows", "Validation Rows"),
                ("validation_subjects", "Validation Subjects"),
                ("feature_count", "Features"),
                ("best_model_name", "Best Model"),
                ("validation_accuracy", "Validation Accuracy"),
            ],
        ),
        artifacts=selected_artifacts(
            result,
            [
                ("output_dir", "Output"),
                ("validation_predictions_path", "Validation Predictions"),
                ("validation_report_path", "Report"),
                ("validation_confusion_matrix_path", "Confusion Matrix"),
            ],
        ),
    )
