# ML Agent Pipeline

This project is an AI agent for running a PPG machine learning pipeline.

My goal is to create an AI agent that can decide which tools to use to process a dataset.

The AI does not directly process the data by itself. Instead, it acts as the planner. It looks at the user request, the current dataset state, and the available tools. Then it chooses the workflow steps. Python executes the selected tools.

## Current goal

The current pipeline focuses on PPG data.

The agent can take an active dataset folder and move it through the workflow:

inspect dataset
→ check compatibility
→ create manifest
→ standardize files
→ preprocess PPG
→ segment signals
→ quality check segments
→ extract features
→ train baseline models
→ generate report

## How the agent works

The project has two main parts:

AI planner
Python tools

The AI planner chooses what should happen next.

The Python tools do the actual work, such as reading files, cleaning data, running preprocessing, training models, and writing reports.

The agent saves decision logs so I can see what the AI selected and why.

## Active tools

The current active tools are:

inspect_active_dataset
check_active_dataset_compatibility
generate_active_dataset_intake_report
generate_active_dataset_manifest
standardize_active_dataset
preprocess_standardized_active_dataset
run_standardized_active_full_pipeline
generate_active_experiment_report
check_evaluation_protocol
list_expected_outputs
get_pipeline_status
recommend_next_step

## Project structure

ml-agent-pipeline/
│
├── real_ppg/
│   ├── workflow_agent_controller.py
│   ├── tools.py
│   ├── dataset_intake.py
│   ├── dataset_standardizer.py
│   ├── preprocess_ppg.py
│   ├── standardized_pipeline.py
│   ├── active_experiment_report.py
│   └── check_evaluation_protocol.py
│
├── docs/
├── archive/
├── README.md
├── requirements.txt
└── .gitignore

## Important files

workflow_agent_controller.py is the main agent entry point.

tools.py is the tool registry. It exposes the safe tools that the AI planner can choose from.

dataset_intake.py inspects a dataset and checks whether the files look compatible with the current PPG pipeline.

dataset_standardizer.py converts compatible PPG files into a standard format.

preprocess_ppg.py cleans and filters standardized PPG signals.

standardized_pipeline.py runs segmentation, quality checks, feature extraction, and baseline model training.

active_experiment_report.py generates a report for the active dataset run.

check_evaluation_protocol.py explains whether the current results are a real biometric evaluation or only a sanity check.

## Running the agent

Set the active dataset in .env:

LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:1.5b
PLANNING_MODE=ai
ACTIVE_DATASET_DIR=data_private/incoming/example_dataset

Then run:

python3 real_ppg/workflow_agent_controller.py

Example prompts:

inspect the active dataset
check if this dataset is compatible
create a manifest
standardize the dataset
run the full active pipeline
generate the experiment report
what should I do next?

## Notes

Private data and outputs are not committed to GitHub.

Ignored local folders include:

data_private/
outputs_private/
reference_private/
venv/
.env

## Current limitation

The pipeline can run end to end, but the model accuracy should not automatically be treated as a final biometric authentication result.

If segments from the same recording appear in both train and test sets, the result can be too optimistic. A stronger evaluation needs a better subject/session split or separate recording sessions.
