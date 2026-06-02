# AI Use Log

## AI Tools Used

- ChatGPT
- Gemini API

## How AI Was Used

AI tools were used as support tools during development, mainly for:

- Clarifying AI agent and machine learning concepts
- Debugging Python and environment issues
- Reviewing project structure and code organization
- Improving documentation wording
- Planning next implementation steps
- Testing the idea of an LLM choosing from predefined Python tools

## Work Reviewed / Run Manually

The project code and outputs were reviewed and tested manually, including:

- Running the pipeline locally
- Testing CSV and Excel loading
- Testing row-wise dataset combining
- Testing index-based dataset merging
- Running multiple model comparison
- Checking generated JSON results
- Reviewing generated Markdown reports
- Verifying best-model selection logic
- Reviewing current limitations before sharing updates

## Current Prototype Status

The current prototype uses sample datasets to test workflow behavior before using real PPG data.

Current capabilities include:

- Loading multiple file formats
- Combining datasets with matching columns
- Merging split-feature datasets using an ID column
- Running multiple classification models
- Comparing model results
- Selecting the best model based on test accuracy
- Generating result reports

## Current Limitations

- Uses sample data, not real PPG data yet
- Accuracy values are only for workflow testing
- Real preprocessing and feature extraction still need to follow the lab’s current PPG pipeline
- Model-selection logic is currently based only on accuracy

## Important Boundary

The LLM does not run arbitrary code. In this prototype, AI is used for learning, debugging, planning, and tool-selection experiments. The actual data loading, model training, evaluation, and report generation are done by Python functions.