# AI Use Log

## AI Tools Used

* ChatGPT
* Gemini API

## How AI Was Used

AI tools were used as support tools during development, mainly for:

* Clarifying AI agent and machine learning concepts
* Debugging Python and environment issues
* Reviewing project structure and code organization
* Improving documentation wording
* Planning next implementation steps
* Understanding the structure of the processed PPG dataset
* Adapting the workflow from sample datasets to real PPG signal files
* Testing the idea of an LLM choosing from predefined Python tools
* Writing clearer explanations of pipeline limitations and next steps

## Work Reviewed / Run Manually

The project code and outputs were reviewed, tested, and controlled manually. This included:

* Inspecting the processed PPG CSV files
* Confirming that the files contain time and PPG signal values
* Plotting real PPG signals before model training
* Running preprocessing scripts locally
* Running segmentation and quality-checking scripts locally
* Extracting baseline features from accepted PPG segments
* Training and comparing multiple machine-learning models
* Checking generated CSV, JSON, and Markdown outputs
* Reviewing confusion matrices and model reports
* Running the full real PPG pipeline locally
* Testing the LLM agent controller with natural-language requests
* Verifying that the LLM only selects from predefined safe tools
* Testing manual fallback when the Gemini API fails
* Reviewing dataset-label assumptions before documenting results

## Current Prototype Status

The current project has moved beyond the original sample-dataset prototype. It now includes a real PPG pipeline and an LLM-based agent controller.

Current capabilities include:

* Inspecting processed PPG CSV files
* Preprocessing real PPG signals
* Segmenting signals into fixed-length windows
* Running quality checks on signal segments
* Extracting baseline machine-learning features
* Training and comparing multiple baseline classifiers
* Selecting a best model using evaluation metrics
* Analyzing feature importance
* Checking evaluation-protocol limitations
* Generating result reports
* Checking pipeline status
* Recommending next workflow steps
* Using Gemini to interpret natural-language requests and select predefined safe tools
* Using manual tool selection if the Gemini API fails

## Current Limitations

* The processed dataset contains only one recording/session, `R0`, for each subject
* Because there is only one session per subject, current model results should be treated as a sanity check, not final biometric-authentication performance
* A random segment-level train/test split can mix segments from the same recording across training and testing
* Stronger authentication evaluation would require multiple independent recordings or sessions per subject
* The agent can choose and run predefined tools, but it still needs better result summarization before it feels like a full research assistant
* The current system focuses on processed PPG CSV files, not the full raw 220 GB fingerprint image-stream dataset

## Dataset Confirmation

Arfina confirmed that the file numbers in the processed PPG dataset represent subject IDs. For example, `001` is subject 1, `002` is subject 2, and so on.

She also confirmed that `R0` represents the recording/session for that subject, and that only `R0` is available in the processed dataset. There are no additional sessions such as `R1` or `R2`.

This means the filename-based label extraction used in the pipeline is correct, but the one-session dataset structure limits the strength of the evaluation.

## Important Boundary

The LLM does not run arbitrary code.

In this project, AI is used for learning, debugging, planning, documentation support, and LLM-based tool-selection experiments. The actual data loading, preprocessing, segmentation, feature extraction, model training, evaluation, and report generation are done by Python functions that are reviewed and run manually.

In the current agent design, the LLM only selects from predefined safe tools. Python validates the selected tool name before executing the corresponding pipeline function.
