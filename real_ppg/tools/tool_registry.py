try:
    from real_ppg import config
    from real_ppg.tools.tools_dataset import (
        check_active_dataset_compatibility,
        generate_active_dataset_intake_report,
        generate_active_dataset_manifest,
        inspect_active_dataset,
        standardize_active_dataset,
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
        generate_active_experiment_report,
        get_pipeline_status,
        list_expected_outputs,
        recommend_next_step,
    )
except ModuleNotFoundError:
    import config
    from tools_dataset import (
        check_active_dataset_compatibility,
        generate_active_dataset_intake_report,
        generate_active_dataset_manifest,
        inspect_active_dataset,
        standardize_active_dataset,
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
        generate_active_experiment_report,
        get_pipeline_status,
        list_expected_outputs,
        recommend_next_step,
    )


AVAILABLE_TOOLS = {
    "inspect_active_dataset": {
        "function": inspect_active_dataset,
        "description": f"Inspect the active dataset folder from {config.ACTIVE_DATASET_ENV} and summarize files, formats, possible PPG files, subjects, sessions, and sampling rate.",
    },
    "check_active_dataset_compatibility": {
        "function": check_active_dataset_compatibility,
        "description": "Check whether the active dataset looks compatible with the current PPG pipeline and recommend the next step.",
    },
    "generate_active_dataset_intake_report": {
        "function": generate_active_dataset_intake_report,
        "description": "Generate and save a Markdown intake report for the active dataset folder.",
    },
    "generate_active_dataset_manifest": {
        "function": generate_active_dataset_manifest,
        "description": "Generate a structured manifest CSV for the active dataset, listing compatible PPG files, subject IDs, session IDs, columns, sampling rate, duration, and row counts.",
    },
    "standardize_active_dataset": {
        "function": standardize_active_dataset,
        "description": "Generate a manifest for the active dataset and standardize compatible PPG files into clean time/ppg CSV files.",
    },
    "preprocess_standardized_active_dataset": {
        "function": preprocess_standardized_active_dataset,
        "description": "Standardize the active dataset and run preprocessing on the standardized time/ppg CSV files.",
    },
    "run_standardized_active_full_pipeline": {
        "function": run_standardized_active_full_pipeline,
        "description": "Run the active dataset through intake, manifest generation, standardization, preprocessing, segmentation, quality check, and feature extraction.",
    },
    "extract_active_vital_signs": {
        "function": extract_active_vital_signs,
        "description": "Extract PPG-derived vital signs, heart-rate estimates, pulse-interval features, quality flags, and vital-sign reports from the active pipeline outputs.",
    },
    "evaluate_active_authentication": {
        "function": evaluate_active_authentication,
        "description": "Run authentication-style PPG verification using genuine and impostor trials, then report FAR, FRR, EER, AUC, and dataset limitations.",
    },
    "create_active_three_way_split": {
        "function": create_active_three_way_split,
        "description": "Create a 60/20/20 train/test/validation split for the active PPG pipeline outputs.",
    },
    "run_active_train_pipeline": {
        "function": run_active_train_pipeline,
        "description": "Train multiple models on the 60% train split and compare them on the 20% test split.",
    },
    "run_active_validation_pipeline": {
        "function": run_active_validation_pipeline,
        "description": "Evaluate the saved best model on the untouched final 20% validation split without retraining.",
    },
    "generate_active_experiment_report": {
        "function": generate_active_experiment_report,
        "description": "Generate one Markdown report summarizing preprocessing, segmentation, quality, features, dedicated training results, validation results, and limitations.",
    },
    "check_evaluation_protocol": {
        "function": check_evaluation_protocol,
        "description": "Check whether the current evaluation protocol is trustworthy or only a sanity check.",
    },
    "list_expected_outputs": {
        "function": list_expected_outputs,
        "description": "List expected output files and show whether each one exists.",
    },
    "get_pipeline_status": {
        "function": get_pipeline_status,
        "description": "Check which pipeline steps are complete, which outputs exist, and what is missing.",
    },
    "recommend_next_step": {
        "function": recommend_next_step,
        "description": "Recommend the next useful ML pipeline step based on current pipeline status.",
    },
}
