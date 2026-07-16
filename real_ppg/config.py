DATASET_ARFINA = "arfina"
DATASET_SEEING_RED = "seeing_red"
DATASET_CFISHR = "cfishr"

DATASET_DIRS = {
    DATASET_ARFINA: "data_private/arfina_processed/data",
    DATASET_SEEING_RED: "data_private/seeing_red_agent_ready/data",
}

ENV_FILE_NAME = ".env"
ACTIVE_DATASET_ENV = "ACTIVE_DATASET_DIR"

DATA_DIR_NAME = "data"
OUTPUTS_PRIVATE_DIR = "outputs_private"
ACTIVE_RUNS_DIR = "active_runs"

PIPELINE_DIR_NAME = "pipeline"
PREPROCESSED_DIR_NAME = "preprocessed"
STANDARDIZED_DIR_NAME = "standardized"
SPLITS_DIR_NAME = "splits"
FEATURES_DIR_NAME = "features"
MODELS_DIR_NAME = "models"
VITAL_SIGNS_DIR_NAME = "vital_signs"
AUTHENTICATION_DIR_NAME = "authentication"
TRAIN_PIPELINE_DIR_NAME = "train_pipeline"
VALIDATION_PIPELINE_DIR_NAME = "validation_pipeline"
THREE_WAY_SPLIT_DIR_NAME = "pipeline_60_20_20"

TRAIN_RATIO = 0.60
TEST_RATIO = 0.20
VALIDATION_RATIO = 0.20
STANDARD_TEST_SIZE = TEST_RATIO

PPG_SEGMENT_FEATURES_FILENAME = "ppg_segment_features.csv"
TRAIN_FEATURES_FILENAME = "train_features.csv"
TEST_FEATURES_FILENAME = "test_features.csv"
VALIDATION_FEATURES_FILENAME = "validation_features.csv"
SPLIT_SUMMARY_BY_SUBJECT_FILENAME = "split_summary_by_subject.csv"

INTAKE_REPORT_FILENAME = "intake_report.md"
MANIFEST_FILENAME = "manifest.csv"
EXPERIMENT_REPORT_FILENAME = "experiment_report.md"
ACTIVE_DATASET_EXPERIMENT_REPORT_FILENAME = "active_dataset_experiment_report.md"
THREE_WAY_SPLIT_REPORT_FILENAME = "three_way_split_report.md"
CROSS_SESSION_SPLIT_REPORT_FILENAME = "cross_session_split_report.md"
TRAIN_PIPELINE_REPORT_FILENAME = "train_pipeline_report.md"
VALIDATION_PIPELINE_REPORT_FILENAME = "validation_pipeline_report.md"
MODEL_RESULTS_FILENAME = "model_results.csv"
MODEL_REPORT_FILENAME = "model_report.md"
BEST_MODEL_FILENAME = "best_model.joblib"
FEATURE_SCHEMA_FILENAME = "feature_schema.json"

PREPROCESSING_SUMMARY_FILENAME = "preprocessing_summary.csv"
SEGMENT_SUMMARY_FILENAME = "segment_summary.csv"
QUALITY_SUMMARY_FILENAME = "quality_summary.csv"

VITAL_SIGNS_BY_SEGMENT_FILENAME = "vital_signs_by_segment.csv"
VITAL_SIGNS_SUMMARY_BY_SUBJECT_FILENAME = "vital_signs_summary_by_subject.csv"
VITAL_SIGNS_REPORT_FILENAME = "vital_signs_report.md"

AUTHENTICATION_TRIALS_FILENAME = "authentication_trials.csv"
AUTHENTICATION_THRESHOLDS_FILENAME = "authentication_thresholds.csv"
AUTHENTICATION_METRICS_FILENAME = "authentication_metrics.csv"
AUTHENTICATION_REPORT_FILENAME = "authentication_report.md"
AUTHENTICATION_LIMITATION_REPORT_FILENAME = "authentication_limitation_report.md"
