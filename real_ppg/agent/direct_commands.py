DIRECT_TOOL_COMMANDS = {
    "status": "get_pipeline_status",
    "outputs": "list_expected_outputs",
    "next": "recommend_next_step",
    "recommend": "recommend_next_step",

    "inspect-active": "inspect_active_dataset",
    "active": "inspect_active_dataset",

    "compat": "check_active_dataset_compatibility",
    "compatibility": "check_active_dataset_compatibility",
    "check-active": "check_active_dataset_compatibility",

    "intake-report": "generate_active_dataset_intake_report",
    "manifest": "generate_active_dataset_manifest",
    "standardize": "standardize_active_dataset",
    "preprocess-active": "preprocess_standardized_active_dataset",

    "run-active": "run_standardized_active_full_pipeline",
    "run-active-full": "run_standardized_active_full_pipeline",

    "vital-signs": "extract_active_vital_signs",

    "authentication": "evaluate_active_authentication",

    "three-way-split": "create_active_three_way_split",
    "split-60-20-20": "create_active_three_way_split",

    "train-pipeline": "run_active_train_pipeline",
    "validation-pipeline": "run_active_validation_pipeline",

    "experiment-report": "generate_active_experiment_report",
    "active-report": "generate_active_experiment_report",
}
