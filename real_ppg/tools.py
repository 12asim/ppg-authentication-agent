from pathlib import Path
import subprocess
import sys


"""
tools.py

Purpose:
    This file turns the real PPG pipeline scripts into clean callable tools.

Why this matters:
    An AI agent should not directly rewrite or run random code.
    It should choose from safe, predefined tools.

Agent idea:
    User request:
        "Run preprocessing"
    Agent chooses:
        preprocess_data()

    User request:
        "Train models"
    Agent chooses:
        train_baseline_models()

This is the bridge between:
    normal Python scripts
    and
    an LLM-controlled AI agent pipeline.
"""


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FILES = {
    "preprocessing_summary": "outputs_private/real_ppg/preprocessing_summary.csv",
    "segment_summary": "outputs_private/real_ppg_segments/segment_summary.csv",
    "quality_summary": "outputs_private/real_ppg_quality/quality_summary.csv",
    "feature_table": "outputs_private/real_ppg_features/ppg_segment_features.csv",
    "model_report": "outputs_private/real_ppg_models/baseline_model_report.md",
    "feature_importance_report": "outputs_private/real_ppg_feature_importance/feature_importance_report.md",
    "protocol_report": "outputs_private/real_ppg_protocol/evaluation_protocol_report.md",
    "final_report": "outputs_private/real_ppg_final_report.md",
}


def run_command(command):
    """
    Run a terminal command safely from Python.

    Returns:
        dictionary with:
            success
            command
            stdout
            stderr

    Why:
        The agent tool should return structured output instead of just printing.
    """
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


def inspect_data():
    """
    Inspect whether the expected private PPG data exists.

    This does not load all data deeply.
    It only checks basic file availability.
    """
    data_dir = PROJECT_ROOT / "data_private/arfina_processed/data"

    if not data_dir.exists():
        return {
            "success": False,
            "message": f"Missing data directory: {data_dir}",
            "file_count": 0,
            "first_files": [],
        }

    files = sorted(data_dir.glob("*_PPG.csv"))

    return {
        "success": True,
        "message": "PPG data directory found.",
        "file_count": len(files),
        "first_files": [file.name for file in files[:5]],
    }


def preprocess_data():
    """
    Run preprocessing on all processed PPG CSV files.

    Output:
        outputs_private/real_ppg/
    """
    return run_command([
        sys.executable,
        "real_ppg/preprocess_arfina_basic.py",
        "--all",
        "--no-show",
    ])


def segment_data():
    """
    Segment preprocessed PPG files into fixed-length windows.

    Output:
        outputs_private/real_ppg_segments/
    """
    return run_command([
        sys.executable,
        "real_ppg/segment_ppg.py",
    ])


def quality_check_segments():
    """
    Run quality checks and copy good segments.

    Output:
        outputs_private/real_ppg_quality/
        outputs_private/real_ppg_good_segments/
    """
    return run_command([
        sys.executable,
        "real_ppg/quality_check_segments.py",
    ])


def extract_features():
    """
    Extract baseline features from good PPG segments.

    Output:
        outputs_private/real_ppg_features/ppg_segment_features.csv
    """
    return run_command([
        sys.executable,
        "real_ppg/extract_features.py",
    ])


def train_baseline_models():
    """
    Train and compare baseline ML models.

    Output:
        outputs_private/real_ppg_models/
    """
    return run_command([
        sys.executable,
        "real_ppg/train_baseline_models.py",
    ])


def check_evaluation_protocol():
    """
    Check whether current train/test setup is research-valid.

    Output:
        outputs_private/real_ppg_protocol/evaluation_protocol_report.md
    """
    return run_command([
        sys.executable,
        "real_ppg/check_evaluation_protocol.py",
    ])


def analyze_feature_importance():
    """
    Analyze Random Forest feature importance.

    Output:
        outputs_private/real_ppg_feature_importance/
    """
    return run_command([
        sys.executable,
        "real_ppg/feature_importance.py",
    ])


def generate_final_report():
    """
    Generate one combined final Markdown report.

    Output:
        outputs_private/real_ppg_final_report.md
    """
    return run_command([
        sys.executable,
        "real_ppg/generate_final_report.py",
    ])


def run_full_pipeline():
    """
    Run the full real PPG pipeline with one tool call.

    This tool calls the existing full-pipeline script.

    Current full pipeline:
        preprocessing
        segmentation
        quality check
        feature extraction
        model training
        evaluation protocol check

    Note:
        Feature importance and final report can be called separately
        if they are not included inside run_real_ppg_pipeline.py.
    """
    return run_command([
        sys.executable,
        "real_ppg/run_real_ppg_pipeline.py",
    ])


def list_expected_outputs():
    """
    List the expected output files and whether they currently exist.

    This is useful for checking whether the pipeline has already produced
    its main output files.
    """
    output_status = {}

    for name, relative_path in OUTPUT_FILES.items():
        path = PROJECT_ROOT / relative_path
        output_status[name] = {
            "path": relative_path,
            "exists": path.exists(),
        }

    return {
        "success": True,
        "outputs": output_status,
    }


def get_pipeline_status():
    """
    Check the current status of the real PPG pipeline.

    This helps the agent understand:
        - whether the data exists
        - which pipeline steps are complete
        - which pipeline steps are missing
        - which important output files exist

    This makes the agent more useful than a simple command runner.
    """
    output_status = list_expected_outputs()
    outputs = output_status["outputs"]

    completed_steps = []
    missing_steps = []

    step_map = {
        "preprocessing_summary": "preprocessing",
        "segment_summary": "segmentation",
        "quality_summary": "quality checking",
        "feature_table": "feature extraction",
        "model_report": "baseline model training",
        "feature_importance_report": "feature importance analysis",
        "protocol_report": "evaluation protocol check",
        "final_report": "final report generation",
    }

    for output_name, step_name in step_map.items():
        if outputs[output_name]["exists"]:
            completed_steps.append(step_name)
        else:
            missing_steps.append(step_name)

    data_status = inspect_data()

    return {
        "success": True,
        "data_available": data_status.get("success", False),
        "file_count": data_status.get("file_count", 0),
        "completed_steps": completed_steps,
        "missing_steps": missing_steps,
        "outputs": outputs,
    }


def recommend_next_step():
    """
    Recommend the next useful step based on current pipeline status.

    This does not train a model or change files.
    It helps the agent reason about workflow progress.

    The recommendation is intentionally conservative:
        - It follows the ML pipeline order.
        - It does not overclaim results.
        - It reminds us about dataset-label/session confirmation when outputs are complete.
    """
    status = get_pipeline_status()

    if not status["data_available"]:
        recommendation = (
            "Add the private PPG dataset before running the pipeline."
        )

    elif "preprocessing" in status["missing_steps"]:
        recommendation = (
            "Run preprocessing next because the raw PPG files exist but cleaned outputs are missing."
        )

    elif "segmentation" in status["missing_steps"]:
        recommendation = (
            "Run segmentation next because preprocessing is complete but signal segments are missing."
        )

    elif "quality checking" in status["missing_steps"]:
        recommendation = (
            "Run the quality check next to remove bad PPG segments before feature extraction."
        )

    elif "feature extraction" in status["missing_steps"]:
        recommendation = (
            "Extract features next because good segments exist but the ML feature table is missing."
        )

    elif "baseline model training" in status["missing_steps"]:
        recommendation = (
            "Train baseline models next because the feature table exists but model results are missing."
        )

    elif "evaluation protocol check" in status["missing_steps"]:
        recommendation = (
            "Check the evaluation protocol next to determine whether the results are trustworthy or only a sanity check."
        )

    elif "feature importance analysis" in status["missing_steps"]:
        recommendation = (
            "Run feature importance analysis next to understand which extracted features the model uses most."
        )

    elif "final report generation" in status["missing_steps"]:
        recommendation = (
            "Generate the final report next to combine the pipeline results into one Markdown report."
        )

    else:
        recommendation = (
            "The current pipeline outputs are complete. The next research step is to document the current agent-controlled ML pipeline, confirm the dataset labels and session meaning with Arfina, and improve the agent's result-summary ability."
        )

    return {
        "success": True,
        "recommendation": recommendation,
        "completed_steps": status["completed_steps"],
        "missing_steps": status["missing_steps"],
        "file_count": status["file_count"],
    }


if __name__ == "__main__":
    print("This file defines agent-callable tools for the real PPG pipeline.")
    print()
    print("Available tools:")
    print("- inspect_data")
    print("- preprocess_data")
    print("- segment_data")
    print("- quality_check_segments")
    print("- extract_features")
    print("- train_baseline_models")
    print("- check_evaluation_protocol")
    print("- analyze_feature_importance")
    print("- generate_final_report")
    print("- run_full_pipeline")
    print("- list_expected_outputs")
    print("- get_pipeline_status")
    print("- recommend_next_step")