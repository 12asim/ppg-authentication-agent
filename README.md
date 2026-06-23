# AI-guided PPG processing and authentication pipeline

This repository contains a prototype AI-guided workflow for processing photoplethysmography (PPG) data. The project is designed around an end-to-end pipeline: load PPG data, standardize file formats, preprocess signals, segment recordings, extract features and vital signs, compare machine learning models, run authentication-style evaluation, and generate reports.

The current prototype supports two types of evaluation:

1. A same-session baseline using the Arfina processed PPG dataset.
2. A cross-session evaluation using the public Seeing Red dataset.

The goal is not only to get high accuracy, but to make the pipeline honest about what each result means. The system reports when an experiment is only a segment-level baseline and when it is a stronger cross-session evaluation.

## Current capabilities

- Dataset intake and standardization for CSV-based PPG files
- PPG preprocessing and segmentation
- Segment quality checks
- Baseline feature extraction
- Vital-sign extraction from PPG segments
- Model comparison across multiple algorithms
- Authentication-style evaluation with genuine and impostor trials
- FAR, FRR, EER, and AUC reporting
- Cross-session train/test splitting
- Limitation reporting for authentication claims
- Agent controller for running workflow tools

## Models currently compared

- Random Forest
- Logistic Regression
- Linear Discriminant Analysis
- Support Vector Machine
- K-Nearest Neighbors
- Decision Tree

## Main results so far

### Arfina processed PPG dataset

The pipeline successfully processes the Arfina dataset and compares multiple models.

- Subjects: 46
- Good vital-sign segments: 459
- Best identification model: Decision Tree
- Best held-out segment accuracy: 0.89899
- Authentication-style baseline best model: Random Forest
- Authentication-style baseline EER: 0.02076
- Authentication-style baseline AUC: 0.99798

This result should be interpreted as a segment-level baseline because the detected dataset structure contains one session label.

### Seeing Red cross-session dataset

The pipeline was also tested on the public Seeing Red dataset. The videos were converted into PPG CSV files, then split so that train and test data do not share the same subject-session recordings.

- Subjects: 14
- Recordings: 128
- Train feature rows: 454
- Test feature rows: 56
- Subject-session overlap between train and test: none
- Best cross-session authentication model: Random Forest
- Cross-session EER: 0.33722
- Cross-session AUC: 0.74284

This result is more realistic than the segment-level baseline. It shows that cross-session PPG authentication is significantly harder, which is an important finding for the project.

## Running the agent

Create a `.env` file with the active dataset path and model settings. Example:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_URL=http://localhost:11434/api/chat
PLANNING_MODE=ai
ACTIVE_DATASET_DIR=data_private/arfina_processed/data
```

Then run:

```bash
python real_ppg/workflow_agent_controller.py
```

Useful agent commands include:

```text
status
inspect-active
standardize
preprocess-active
run-active
vital-signs
authentication
experiment-report
```

## Seeing Red workflow

The Seeing Red dataset starts as smartphone videos. The extraction script converts each video into a PPG CSV file.

```bash
python scripts/extract_seeing_red_ppg.py \
  --videos-root "../seeing-red/data/videos" \
  --output-root data_private/seeing_red_extracted/data \
  --metadata-path data_private/seeing_red_extracted/metadata.csv \
  --overwrite
```

The extracted files can then be renamed into an agent-ready structure and processed by the main pipeline.

After feature extraction, a cross-session split can be created with:

```bash
python scripts/create_cross_session_split.py \
  --pipeline-root outputs_private/active_runs/seeing_red_agent_ready_data/pipeline \
  --output-root outputs_private/active_runs/seeing_red_agent_ready_data/pipeline_cross_session
```

Then authentication can be evaluated with:

```bash
python real_ppg/authentication_evaluation.py \
  --pipeline-root outputs_private/active_runs/seeing_red_agent_ready_data/pipeline_cross_session
```

## Data and output folders

Private datasets and generated outputs are not included in this repository.

Recommended local-only folders:

```text
data_private/
outputs_private/
```

These folders should stay out of version control.

## Important limitations

The pipeline can run authentication-style evaluation, but the strength of the claim depends on the dataset split.

A random segment split can show whether the model separates subjects inside a dataset, but it does not prove real cross-session authentication.

A cross-session split is stronger because the model trains on one set of recordings and tests on different recordings from the same subjects.

Even cross-session results are not final real-world validation. More data, different devices, different days, and different conditions would be needed before making strong deployment claims.

## Project status

This repository is a professor-facing prototype. The main workflow is functional, and the current results show both the promise and the difficulty of PPG-based authentication.
