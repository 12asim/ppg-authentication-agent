# ML Agent Pipeline

AI-agent-controlled machine-learning pipeline for PPG data.

This project explores how an LLM-based agent can automate a real machine-learning workflow. The current version focuses on processed PPG signal data and includes tools for data inspection, preprocessing, segmentation, quality checking, feature extraction, model training, feature-importance analysis, evaluation-protocol checking, output tracking, next-step recommendation, and report generation.

## Current Status

The real PPG pipeline can run end-to-end on the processed dataset provided for this research project. The current local dataset contains 46 PPG CSV files.

The agent can interpret natural-language requests and select from predefined safe tools. The LLM does not run arbitrary code. It only chooses which pipeline tool should run, and Python validates the selected tool before execution.

## What the Agent Can Do

The agent can understand requests such as:

```text
Can you check if the PPG data is there?
What is the current pipeline status?
What should I do next?
Can you show me which outputs exist?
Generate the final report.
Run the whole pipeline.
```

Then it selects and runs the correct safe tool.

## Demo Screenshot

The LLM agent can interpret a natural-language request, select a predefined safe tool, and return the current pipeline status.

![LLM agent demo](docs/images/llm_agent_demo.png)

## Main Features

- Inspect processed PPG CSV files
- Preprocess raw PPG signals
- Segment signals into fixed-length windows
- Run quality checks on segments
- Extract baseline machine-learning features
- Train and compare baseline classifiers
- Analyze feature importance
- Check evaluation-protocol limitations
- Generate a final Markdown report
- Report pipeline status
- Recommend the next workflow step
- Use Gemini for natural-language tool selection
- Use manual fallback if the LLM API fails

## Project Structure

```text
ml-agent-pipeline/
│
├── real_ppg/       Active real PPG pipeline and agent tools
├── docs/           Project notes, reports, and architecture documentation
├── archive/        Earlier prototypes and learning-stage experiments
├── examples/       Example/sample files
│
├── README.md
├── requirements.txt
├── main.py
└── .gitignore
```

Private data, private outputs, API keys, and private reference code are intentionally ignored by Git.

Ignored local folders include:

```text
data_private/
outputs_private/
reference_private/
venv/
.env
```

## Active Entry Points

### LLM Agent Controller

```bash
python real_ppg/llm_agent_controller.py
```

This is the main agent entry point. It uses Gemini to interpret the user's request and select one predefined safe tool.

### Tool Layer

```text
real_ppg/tools.py
```

This file defines the safe tools that the agent is allowed to run.

### Full Pipeline Runner

```bash
python real_ppg/run_real_ppg_pipeline.py
```

This runs the full script-based PPG pipeline.

## Available Agent Tools

The current tool set includes:

```text
inspect_data
preprocess_data
segment_data
quality_check_segments
extract_features
train_baseline_models
analyze_feature_importance
check_evaluation_protocol
generate_final_report
run_full_pipeline
list_expected_outputs
get_pipeline_status
recommend_next_step
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file with your Gemini API key:

```text
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash-lite
```

Run the LLM agent:

```bash
python real_ppg/llm_agent_controller.py
```

Example requests:

```text
Can you check if the PPG data is there?
What is the current pipeline status?
What should I do next?
Can you show me which outputs exist?
Generate the final report.
Run the whole pipeline.
```

## Pipeline Overview

The real PPG workflow currently follows this sequence:

```text
processed PPG CSV files
→ preprocessing
→ segmentation
→ quality checking
→ feature extraction
→ baseline model training
→ feature importance analysis
→ evaluation protocol checking
→ final report generation
```

The agent can run these steps individually or check which steps are already complete.

## Current Results

The current local processed dataset contains 46 PPG CSV files.

The pipeline has successfully produced:

- Preprocessing summary
- Segment summary
- Quality-check summary
- Feature table
- Baseline model report
- Feature-importance report
- Evaluation-protocol report
- Final combined report

The baseline model results are useful as a first sanity check that the pipeline works end-to-end.

## Important Limitation

The current model results should not be treated as final biometric-authentication performance.

The available processed dataset appears to contain only one session per subject. Because of that, a session-based train/test split is probably not possible with the current files alone. The current baseline model result is therefore a segment-level sanity check, not a final authentication result.

The next research step is to confirm the meaning of the file labels and session identifiers, such as whether `001` represents a subject ID and whether `R0` represents a recording/session.

## Agent Architecture

The LLM does not run arbitrary code.

Instead, the architecture is:

```text
User request
→ LLM interprets intent
→ LLM selects a predefined tool
→ Python validates the selected tool name
→ Safe PPG pipeline function runs
→ Result is returned to the user
```

If the Gemini API fails because of overload or another API issue, the system does not fall back to keyword guessing. It asks the user to manually choose a tool from a numbered menu.

This keeps the system transparent, safe, and easier to explain.

## Notes

This repository contains the active research pipeline and earlier archived prototypes. The main current work is in `real_ppg/`.

The `archive/` folder is kept for project history, but it is not the recommended entry point for running the current system.
