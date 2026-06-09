# Full Real PPG Pipeline Run

## Purpose

This document summarizes the full real PPG pipeline run.

The goal was to connect the individual processing steps into a repeatable workflow that can run from raw processed PPG CSV files to model reports.

## Confirmed Dataset Structure

The processed dataset contains 46 CSV files.

Arfina confirmed that the filename encodes the subject ID and recording/session information.

Example:

```text
001_R0_PPG.csv
```

This means:

```text
subject_id = 001
session = R0
```

The dataset only contains `R0` for each subject. There are no additional sessions such as `R1` or `R2`.

## Full Pipeline

The current real PPG workflow follows this sequence:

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

## Pipeline Components

### 1. Data Loading

The pipeline loads processed CSV files with no headers. Each row contains:

```text
time, ppg
```

### 2. Preprocessing

The preprocessing step cleans the raw PPG signal before segmentation and feature extraction.

### 3. Segmentation

The signal is split into fixed-length windows so that each recording can produce multiple training examples.

### 4. Quality Checking

The quality-check step removes weak or unusable segments before feature extraction.

### 5. Feature Extraction

The feature-extraction step converts each accepted PPG segment into a row of numeric features.

The current feature set includes statistical, peak-based, and frequency-based features.

### 6. Baseline Model Training

The pipeline trains and compares multiple baseline machine-learning models.

The current model comparison includes:

* Random Forest
* Logistic Regression
* Linear Discriminant Analysis
* K-Nearest Neighbors
* Decision Tree
* Support Vector Machine

### 7. Feature Importance

The feature-importance step helps identify which extracted features are most useful to the best-performing model.

### 8. Evaluation Protocol Check

The evaluation-protocol step checks whether the model results should be treated as reliable or only as a sanity check.

Because the dataset contains only one recording/session per subject, the current results are still limited.

### 9. Final Report Generation

The final report generator combines the main pipeline outputs into one Markdown report.

## Current Output Files

The current pipeline produces:

* Preprocessing summary
* Segment summary
* Quality-check summary
* Feature table
* Baseline model report
* Feature-importance report
* Evaluation-protocol report
* Final combined report

## Important Limitation

The current full pipeline works end-to-end, but the evaluation is still limited by the dataset structure.

Since each subject only has one recording/session, the current baseline results should not be treated as final authentication performance. The results are useful for verifying that the pipeline works, but stronger evaluation would require additional sessions or independent recordings.

## Current Status

The full real PPG pipeline is now repeatable and can be controlled by the LLM-based agent through predefined safe tools.

The next improvement is to make the agent summarize the results more clearly, explain limitations automatically, and recommend next steps based on pipeline outputs.