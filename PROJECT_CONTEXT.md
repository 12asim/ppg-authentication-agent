# Summer Research 2026 — Dr. Banavar

## Project Description

Design and implementation of an AI agent to execute an end-to-end pipeline to process PPG data. The agent will collect data, perform preprocessing steps, extract vital signs, compare multiple algorithms for authentication, and prepare a report describing the results and interpreting the outputs of the algorithms.

## My Role

Build an AI agent that automates parts of the research pipeline, starting with regression/classification workflows and becoming more complex over time.

The current focus is on building the agent-controlled data and machine learning workflow before adapting it to real PPG data.

## Current Prototype

The project currently has two prototype stages.

### Agent v1

Agent v1 used a small toy dataset to test the basic machine learning pipeline structure.

It can:

- Load a CSV dataset
- Train a Random Forest classifier
- Evaluate accuracy
- Create a confusion matrix
- Save results
- Generate a short report
- Use a simple agent-style structure to trigger tools
- Use Gemini as an optional LLM tool chooser

### Agent v2

Agent v2 extends the project toward Dr. Banavar’s next requirements.

It can:

- Load CSV and Excel files
- Combine datasets by rows when columns match
- Merge split-feature datasets using a shared ID column
- Run multiple classification models
- Compare model results
- Select the best model based on test accuracy
- Save JSON results
- Generate Markdown reports

## Current Limitations

- Current datasets are sample datasets, not real PPG data
- Accuracy values are only used to test workflow behavior
- Real preprocessing and feature extraction still need to follow the lab’s current PPG pipeline
- Model selection is currently based only on accuracy
- Real PPG dataset structure, labels, and file formats still need to be reviewed

## Next Technical Direction

Near-term direction:

- Get PPG datasets from Fatemeh and Arfina
- Review and replicate Arfina’s current pipeline
- Improve dataset loading and validation
- Improve automatic decision-making for combining or merging datasets
- Expand model comparison beyond the current sample workflow
- Later adapt the pipeline to real PPG preprocessing, feature extraction, and authentication

Target long-term workflow:

```text
load PPG data -> preprocess/filter signal -> detect peaks -> extract features -> train authentication models -> compare results -> generate report