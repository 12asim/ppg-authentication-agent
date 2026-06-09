# Summer Research 2026 — Dr. Banavar

## Project Description

Design and implementation of an AI agent to execute an end-to-end pipeline to process PPG data. The agent will collect data, perform preprocessing steps, extract vital signs or features, compare multiple algorithms for authentication, and prepare a report describing the results and interpreting the outputs of the algorithms.

## My Role

My role is to build an AI agent that automates parts of the research pipeline, starting with classification workflows and becoming more complex over time.

The current focus is on building an agent-controlled machine-learning workflow for processed PPG data. The system uses predefined Python tools for the actual computation, while the LLM controller interprets natural-language requests and selects which safe tool should run.

## Project Development

The project has progressed through three main stages.

### Agent v1

Agent v1 used a small toy dataset to test the basic machine-learning pipeline structure.

It can:

* Load a CSV dataset
* Train a Random Forest classifier
* Evaluate accuracy
* Create a confusion matrix
* Save results
* Generate a short report
* Use a simple agent-style structure to trigger tools
* Use Gemini as an optional LLM tool chooser

### Agent v2

Agent v2 extended the project toward Dr. Banavar’s next requirements.

It can:

* Load CSV and Excel files
* Combine datasets by rows when columns match
* Merge split-feature datasets using a shared ID column
* Run multiple classification models
* Compare model results
* Select the best model
* Save JSON results
* Generate Markdown reports

This stage helped test the idea of automating a general machine-learning workflow before moving to real PPG data.

### Real PPG Agent Pipeline

The current version applies the workflow to processed PPG CSV files.

It can:

* Inspect processed PPG CSV files
* Preprocess PPG signals
* Segment signals into fixed-length windows
* Run quality checks on signal segments
* Extract baseline features
* Train and compare multiple baseline machine-learning models
* Analyze feature importance
* Check evaluation-protocol limitations
* Generate reports
* Check pipeline status
* Recommend next workflow steps
* Use Gemini to select from predefined safe tools based on natural-language requests
* Use manual fallback if the Gemini API fails

## Current Dataset Understanding

The current processed dataset contains 46 PPG CSV files.

Arfina confirmed that the file numbers represent subject IDs. For example, `001` is subject 1, `002` is subject 2, and so on.

She also confirmed that `R0` represents the recording/session for that subject. Only `R0` is available for each subject in this processed dataset, and there are no additional sessions such as `R1` or `R2`.

There is no separate label file because the subject ID and session information are encoded directly in the filename.

Example:

```text
001_R0_PPG.csv
```

This is interpreted as:

```text
subject_id = 001
session = R0
```

## Current Pipeline

The current real PPG workflow is:

```text
processed PPG CSV files
-> preprocessing
-> segmentation
-> quality checking
-> feature extraction
-> baseline model training
-> feature importance analysis
-> evaluation protocol checking
-> final report generation
```

The LLM agent can run these steps through predefined safe tools.

## Agent Design

The LLM does not run arbitrary code.

The current architecture is:

```text
user request
-> LLM interprets intent
-> LLM selects a predefined tool
-> Python validates the selected tool name
-> safe PPG pipeline function runs
-> result is returned
```

If Gemini fails because of an API issue or high demand, the system uses manual tool selection instead of keyword guessing.

## Current Limitations

* The processed dataset contains only one recording/session per subject.
* The current baseline model results should be treated as a sanity check, not final biometric-authentication performance.
* A random segment-level train/test split can mix segments from the same recording across training and testing.
* Stronger authentication evaluation would require multiple independent recordings or sessions per subject.
* The agent can choose and run predefined tools, but it still needs better result summarization before it feels like a full research assistant.
* The current system works with processed PPG CSV files, not the full raw CFISHR fingerprint image-stream dataset.

## Next Technical Direction

Near-term direction:

* Improve the agent’s ability to summarize model results and pipeline limitations
* Make the agent explain the current status of the workflow in clearer research language
* Continue improving report generation and interpretation
* Ask Dr. Banavar whether the next priority should be agent behavior or deeper model/evaluation work
* Keep the large raw CFISHR dataset out of scope unless it becomes necessary for the project direction

Target workflow:

```text
load PPG data
-> preprocess/filter signal
-> segment signal
-> check segment quality
-> extract features
-> train authentication or identification models
-> compare algorithms
-> interpret limitations
-> generate report
```

## Current Status Summary

The project now has a working real PPG pipeline and an LLM-controlled tool interface. The current system can process the available signal-level PPG CSV files end-to-end and produce reports. The main next step is improving the agent’s research-assistant behavior so it can summarize outputs, explain limitations, and recommend next actions more clearly.
