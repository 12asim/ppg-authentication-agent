try:
    from real_ppg.tools.tools_common import (
        PROJECT_ROOT,
        get_active_dataset_dir,
        get_active_dataset_name,
        get_active_run_dir,
        parse_stdout_json,
        relative_path,
        run_command,
        safe_dataset_name,
    )
    from real_ppg.tools.tools_dataset import (
        check_active_dataset_compatibility,
        generate_active_dataset_intake_report,
        generate_active_dataset_manifest,
        inspect_active_dataset,
        set_active_dataset,
        standardize_active_dataset,
        use_arfina_dataset,
        use_seeing_red_dataset,
    )
    from real_ppg.tools.tools_evaluation import (
        check_evaluation_protocol,
        evaluate_active_authentication,
        extract_active_vital_signs,
    )
    from real_ppg.tools.tools_pipeline import (
        create_active_three_way_split,
        preprocess_standardized_active_dataset,
        run_active_train_pipeline,
        run_active_validation_pipeline,
        run_standardized_active_full_pipeline,
    )
    from real_ppg.tools.tools_reporting import (
        expected_outputs,
        generate_active_experiment_report,
        get_pipeline_status,
        list_expected_outputs,
        recommend_next_step,
    )
except ModuleNotFoundError:
    from tools_common import (
        PROJECT_ROOT,
        get_active_dataset_dir,
        get_active_dataset_name,
        get_active_run_dir,
        parse_stdout_json,
        relative_path,
        run_command,
        safe_dataset_name,
    )
    from tools_dataset import (
        check_active_dataset_compatibility,
        generate_active_dataset_intake_report,
        generate_active_dataset_manifest,
        inspect_active_dataset,
        set_active_dataset,
        standardize_active_dataset,
        use_arfina_dataset,
        use_seeing_red_dataset,
    )
    from tools_evaluation import (
        check_evaluation_protocol,
        evaluate_active_authentication,
        extract_active_vital_signs,
    )
    from tools_pipeline import (
        create_active_three_way_split,
        preprocess_standardized_active_dataset,
        run_active_train_pipeline,
        run_active_validation_pipeline,
        run_standardized_active_full_pipeline,
    )
    from tools_reporting import (
        expected_outputs,
        generate_active_experiment_report,
        get_pipeline_status,
        list_expected_outputs,
        recommend_next_step,
    )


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
