from real_ppg.tools.tools import *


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
