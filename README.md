# AI Agent for PPG Signal Processing and Authentication

This repository contains a prototype AI-guided workflow for processing photoplethysmography (PPG) data. The project is designed as an end-to-end pipeline that can load PPG files, standardize file formats, preprocess signals, segment recordings, check signal quality, extract features, estimate vital-sign information, compare machine learning models, evaluate authentication-style performance, and generate reports.

The main goal is not only to train a model, but to build a repeatable workflow that can process PPG data and clearly report what the results do and do not prove.

## Project overview

The workflow follows this structure:

1. Load PPG files from the active dataset folder.
2. Standardize different input files into a consistent format.
3. Preprocess the PPG signal.
4. Segment recordings into analysis windows.
5. Check segment quality.
6. Extract baseline PPG features.
7. Estimate vital-sign information from pulse peaks.
8. Compare multiple machine learning models.
9. Evaluate authentication-style performance.
10. Generate reports and limitation notes.

The project also includes a train/test/validation workflow:

- 60% training split: used to train models.
- 20% test split: used to compare models and select the best one.
- 20% validation split: held out until the final validation pipeline, then used without retraining or tuning.

## Main agent workflow

Run the agent:

```bash
python -m real_ppg.workflow_agent_controller
```

Then use these final workflow commands:

```text
three-way-split
train-pipeline
validation-pipeline
```

These commands create the 60/20/20 split, train models on the 60% training split, compare them on the 20% test split, and validate the saved best model on the final untouched 20% validation split.

## Current capabilities

- Dataset intake for CSV-based PPG files
- PPG standardization
- PPG preprocessing and segmentation
- Segment quality checks
- Baseline feature extraction
- Vital-sign extraction from PPG segments
- Model comparison across multiple algorithms
- Authentication-style evaluation using genuine and impostor trials
- FAR, FRR, EER, and AUC reporting
- 60/20/20 train/test/validation splitting
- Separate training and validation pipelines
- Agent controller for running workflow tools
- Report generation and limitation reporting

## Models compared

The pipeline currently compares:

- Random Forest
- Logistic Regression
- Linear Discriminant Analysis
- Support Vector Machine
- K-Nearest Neighbors
- Decision Tree

## Main dataset used

The current primary dataset is the processed PPG dataset provided by Arfina. The dataset contains 46 subjects and one detected session label.

Because this dataset has one session per subject, the current 60/20/20 workflow should be interpreted as segment-level validation. The validation rows are held out from training and model selection, but they are still segments from the same overall recording/session structure. This means the result is useful as a held-out segment-level evaluation, but it should not be described as proof of cross-session or different-day generalization.

## Current 60/20/20 workflow result

The 60/20/20 split was created from the Arfina processed PPG feature table.

- Total feature rows: 495
- Train rows: 298
- Test rows: 95
- Validation rows: 102
- Train subjects: 46
- Test subjects: 45
- Validation subjects: 46

The training pipeline trains multiple models on the 60% training split and compares them on the 20% test split.

Current best model:

- Best model: Random Forest
- Train accuracy: 1.00000
- Test accuracy: 0.93684
- Generalization gap: 0.06316

The validation pipeline then loads the saved best model and evaluates it on the final untouched 20% validation split. It does not train or tune any model during validation.

- Validation accuracy: 0.89216

## Vital-sign extraction

The vital-sign module estimates physiological information from segmented PPG signals. It detects pulse peaks, estimates heart rate, calculates pulse-interval features, and flags low-quality segments.

The current vital-sign workflow reports:

- Total analyzed segments: 495
- Strict good segments: 459
- Warning segments: 36
- Failed segments: 0
- Mean heart rate across strict good segments: about 83.04 bpm
- Median heart rate across strict good segments: about 82.62 bpm

These values are research pipeline outputs, not medical-grade measurements.

## Authentication-style evaluation

The authentication evaluation simulates a login-style task. A PPG segment claims an identity, and the model gives a score for whether that claim should be accepted or rejected.

The system creates:

- Genuine trials, where the claimed identity matches the true subject.
- Impostor trials, where the claimed identity does not match the true subject.

It then reports metrics such as:

- FAR: false accept rate
- FRR: false reject rate
- EER: equal error rate
- AUC: area under the ROC curve

## Setup

Create a local `.env` file. Private API keys and data paths should not be committed.

Example:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_URL=http://localhost:11434/api/chat
PLANNING_MODE=ai
ACTIVE_DATASET_DIR=data_private/arfina_processed/data
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Advanced agent commands

These commands are useful for debugging or running individual stages:

```text
status
inspect-active
manifest
standardize
preprocess-active
run-active
vital-signs
authentication
experiment-report
```

## Manual 60/20/20 workflow commands

The agent commands above are recommended for normal use. The manual commands below are kept for debugging and reproducibility.

Create the 60/20/20 split:

```bash
python scripts/create_three_way_split.py \
  --pipeline-root outputs_private/active_runs/arfina_processed_data/pipeline \
  --output-root outputs_private/active_runs/arfina_processed_data/pipeline_60_20_20 \
  --mode auto \
  --seed 42
```

Run the training pipeline:

```bash
python real_ppg/train_pipeline.py \
  --split-root outputs_private/active_runs/arfina_processed_data/pipeline_60_20_20 \
  --output-dir outputs_private/active_runs/arfina_processed_data/train_pipeline
```

Run the validation pipeline:

```bash
python real_ppg/validation_pipeline.py \
  --split-root outputs_private/active_runs/arfina_processed_data/pipeline_60_20_20 \
  --train-output-dir outputs_private/active_runs/arfina_processed_data/train_pipeline \
  --output-dir outputs_private/active_runs/arfina_processed_data/validation_pipeline
```

## Output folders

Private datasets and generated outputs are not included in this repository.

Recommended local-only folders:

```text
data_private/
outputs_private/
```

These folders should stay out of version control.

## Important limitations

The strength of an authentication result depends on the dataset split.

For the Arfina processed PPG dataset, the current 60/20/20 workflow uses held-out segments. The final 20% validation set was not used during training or model selection, but the dataset has one detected session per subject. Therefore, this is segment-level validation, not cross-session validation.

A stronger cross-session evaluation would require multiple recordings or sessions per subject, such as recordings collected on different days or under different conditions.