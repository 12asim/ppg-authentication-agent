# Banavar Meeting Notes

## Main update

I updated the project from the sample-data prototype into a real PPG agent pipeline.

The important update is that the AI agent can now interpret a natural-language request, select from predefined safe pipeline tools, and run the matching PPG workflow step.

The LLM does not run arbitrary code. It only chooses from the tools that I already defined in Python.

## What the current system can do

The current pipeline can:

* inspect the PPG dataset
* preprocess the PPG signals
* split signals into segments
* run quality checks
* extract baseline features
* train and compare multiple ML models
* analyze feature importance
* check the evaluation protocol
* generate reports
* show pipeline status
* recommend the next workflow step

## How the agent works

The workflow is:

```text
user request
-> Gemini interprets the request
-> Gemini selects a predefined tool
-> Python validates the selected tool
-> the selected PPG pipeline step runs
-> the result is returned
```

If Gemini fails or the API is overloaded, the system falls back to manual tool selection. It does not go back to keyword guessing.

## Demo phrases to show

I can run:

```bash
python real_ppg/llm_agent_controller.py
```

Then ask:

```text
What is the current pipeline status?
```

Expected result:

```text
LLM selected tool: get_pipeline_status
```

Then ask:

```text
What should I do next?
```

Expected result:

```text
LLM selected tool: recommend_next_step
```

This shows that the agent is not just running one script. It is choosing tools based on natural-language requests.

## Dataset update

Arfina confirmed the dataset labels.

The file numbers are subject IDs.

Example:

```text
001_R0_PPG.csv
```

means:

```text
subject_id = 001
session = R0
```

She also confirmed that only R0 exists for each subject. There are no R1 or R2 sessions.

## Important limitation

Because there is only one recording/session per subject, the current model results are only a sanity check.

The model can train and produce results, but I should not treat the current accuracy as final authentication performance.

A stronger authentication evaluation would need more than one recording or session per subject.

## Repository update

I also cleaned the GitHub repository.

The repo now has:

* `real_ppg/` for the current PPG agent pipeline
* `docs/` for clean project documentation
* `archive/` for the older prototype work
* `AI_USE_LOG.md`
* `PROJECT_CONTEXT.md`
* updated `README.md`

## What I want to ask

My main question is about the next priority.

Should I focus next on improving the AI agent behavior, such as:

* better result summaries
* better report interpretation
* automatic explanation of limitations
* stronger next-step recommendations

or should I focus more on the ML/evaluation side, such as:

* better evaluation protocol
* different model comparison methods
* authentication-specific metrics
* working with more datasets

## Question about the big CFISHR dataset

I looked at the full CFISHR dataset. It is about 220 GB and appears to contain raw fingerprint image streams, not simple PPG CSV files.

Since my role is to build the AI agent for automating the ML pipeline, I want to confirm whether the raw 220 GB dataset should be in scope now, or whether I should continue working with the processed PPG CSV files.

## Simple meeting summary to say

I built the real PPG pipeline and connected it to an LLM-based agent controller. The agent can now understand natural-language requests, select a predefined safe tool, and run the corresponding PPG workflow step. The pipeline works end-to-end, but the current model results are only a sanity check because the dataset has only one session per subject. I cleaned the repository and documented the current status. For the next step, I want to confirm whether I should focus more on improving the agent behavior or improving the ML evaluation side.
