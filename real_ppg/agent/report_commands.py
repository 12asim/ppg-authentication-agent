from pathlib import Path

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


REPORT_COMMANDS = {
    "show-arfina-report": [
        Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "arfina_processed_data" / config.THREE_WAY_SPLIT_DIR_NAME / config.THREE_WAY_SPLIT_REPORT_FILENAME,
        Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "arfina_processed_data" / config.TRAIN_PIPELINE_DIR_NAME / config.TRAIN_PIPELINE_REPORT_FILENAME,
        Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "arfina_processed_data" / config.VALIDATION_PIPELINE_DIR_NAME / config.VALIDATION_PIPELINE_REPORT_FILENAME,
    ],
    "show-seeing-red-report": [
        Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "seeing_red_agent_ready_data" / "pipeline_60_20_20_mixed_sessions" / config.THREE_WAY_SPLIT_REPORT_FILENAME,
        Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "seeing_red_agent_ready_data" / "train_pipeline_mixed_sessions" / config.TRAIN_PIPELINE_REPORT_FILENAME,
        Path(config.OUTPUTS_PRIVATE_DIR) / config.ACTIVE_RUNS_DIR / "seeing_red_agent_ready_data" / "validation_pipeline_mixed_sessions" / config.VALIDATION_PIPELINE_REPORT_FILENAME,
    ],
}
