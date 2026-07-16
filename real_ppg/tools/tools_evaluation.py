import sys

try:
    from real_ppg.evaluation.vital_signs import extract_vital_signs
except ImportError:
    from vital_signs import extract_vital_signs

try:
    from real_ppg.evaluation.authentication_evaluation import run_authentication_evaluation
except ImportError:
    from authentication_evaluation import run_authentication_evaluation

try:
    from real_ppg import config
    from real_ppg.tools.tools_common import (
        get_active_run_dir,
        make_tool_result,
        relative_path,
        run_command,
        selected_artifacts,
        selected_values,
    )
except ModuleNotFoundError:
    import config
    from tools_common import (
        get_active_run_dir,
        make_tool_result,
        relative_path,
        run_command,
        selected_artifacts,
        selected_values,
    )


def extract_active_vital_signs():
    active_run_dir = get_active_run_dir()
    pipeline_root = active_run_dir / config.PIPELINE_DIR_NAME

    feature_table_path = pipeline_root / config.PPG_SEGMENT_FEATURES_FILENAME

    if not feature_table_path.exists():
        raw = {
            "success": False,
            "message": f"Missing {config.PPG_SEGMENT_FEATURES_FILENAME}. Run the full active pipeline before extracting vital signs.",
            "pipeline_root": relative_path(pipeline_root),
            "expected_feature_table": relative_path(feature_table_path),
        }
        return make_tool_result(
            raw,
            title="Active Vital Signs",
            artifacts=selected_artifacts(raw, [("pipeline_root", "Pipeline"), ("expected_feature_table", "Expected Feature Table")]),
            recommendations=[raw.get("message")],
        )

    result = extract_vital_signs(
        pipeline_root=pipeline_root,
        default_fs=14.0,
    )

    return make_tool_result(
        result,
        title="Active Vital Signs",
        metrics=selected_values(
            result,
            [
                ("total_segments", "Segments"),
                ("strict_valid_vital_segments", "Strict Valid Segments"),
                ("warning_vital_segments", "Warning Segments"),
                ("failed_vital_segments", "Failed Segments"),
                ("usable_vital_segments", "Usable Segments"),
                ("quality_counts", "Quality Counts"),
                ("mean_hr_bpm_good_only", "Mean HR Good Only"),
                ("median_hr_bpm_good_only", "Median HR Good Only"),
                ("mean_hr_bpm_good_plus_warning", "Mean HR Good And Warning"),
                ("median_hr_bpm_good_plus_warning", "Median HR Good And Warning"),
            ],
        ),
        artifacts=selected_artifacts(
            result,
            [
                ("output_dir", "Output"),
                ("vital_signs_by_segment_path", "By Segment"),
                ("vital_signs_summary_by_subject_path", "By Subject"),
                ("vital_signs_report_path", "Report"),
            ],
        ),
    )


def evaluate_active_authentication():
    active_run_dir = get_active_run_dir()
    pipeline_root = active_run_dir / config.PIPELINE_DIR_NAME
    split_root = active_run_dir / config.THREE_WAY_SPLIT_DIR_NAME

    train_features_path = split_root / config.SPLITS_DIR_NAME / config.TRAIN_FEATURES_FILENAME
    test_features_path = split_root / config.SPLITS_DIR_NAME / config.TEST_FEATURES_FILENAME

    if not train_features_path.exists() or not test_features_path.exists():
        raw = {
            "success": False,
            "message": "Missing 60/20/20 train/test feature split. Run three-way-split before authentication evaluation.",
            "train_features_path": relative_path(train_features_path),
            "test_features_path": relative_path(test_features_path),
        }
        return make_tool_result(
            raw,
            title="Active Authentication Evaluation",
            artifacts=selected_artifacts(raw, [("train_features_path", "Train Features"), ("test_features_path", "Test Features")]),
            recommendations=[raw.get("message")],
        )

    result = run_authentication_evaluation(
        pipeline_root=split_root,
        output_dir=pipeline_root / config.AUTHENTICATION_DIR_NAME,
    )

    return make_tool_result(
        result,
        title="Active Authentication Evaluation",
        metrics=selected_values(
            result,
            [
                ("feature_count", "Features"),
                ("train_rows", "Train Rows"),
                ("test_rows", "Test Rows"),
                ("subject_count", "Subjects"),
                ("tested_subject_count", "Tested Subjects"),
                ("missing_test_subjects", "Missing Test Subjects"),
                ("model_count", "Models"),
                ("successful_model_count", "Successful Models"),
                ("trial_count", "Trials"),
                ("limitation_level", "Limitation Level"),
                ("best_model", "Best Model"),
                ("best_EER", "Best EER"),
                ("best_EER_threshold", "Best EER Threshold"),
                ("best_AUC", "Best AUC"),
                ("allowed_claim", "Allowed Claim"),
                ("not_allowed_claim", "Not Allowed Claim"),
            ],
        ),
        artifacts=selected_artifacts(
            result,
            [
                ("output_dir", "Output"),
                ("authentication_trials_path", "Trials"),
                ("authentication_thresholds_path", "Thresholds"),
                ("authentication_metrics_path", "Metrics"),
                ("authentication_report_path", "Report"),
                ("authentication_limitation_report_path", "Limitation Report"),
            ],
        ),
    )


def check_evaluation_protocol():
    result = run_command([
        sys.executable,
        "real_ppg/evaluation/check_evaluation_protocol.py",
    ])

    return make_tool_result(
        result,
        title="Evaluation Protocol Check",
    )
