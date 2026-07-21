# AI-Assisted PPG Authentication Agent

ML Agent Pipeline is an AI-assisted machine learning workflow for photoplethysmography (PPG) biometric authentication research. Developed as an undergraduate research project at Clarkson University under the supervision of Dr. Mahesh Banavar, the project provides an end-to-end pipeline for processing raw PPG recordings, training biometric identification models, evaluating authentication performance, and generating reproducible experiment reports.

## Pipeline overview

```text
Raw PPG Recordings
        │
        ▼
Dataset Intake
        │
        ▼
Standardization
        │
        ▼
Preprocessing
        │
        ▼
Segmentation
        │
        ▼
Quality Assessment
        │
        ▼
Feature Extraction
        │
        ▼
Train / Validation / Test Split
        │
        ├───────────────┐
        ▼               ▼
Identification     Authentication
(Random Forest)    (Enrollment → Templates → Cosine Similarity)
```

## AI-assisted workflow

The repository contains an AI workflow controller that can orchestrate supported pipeline operations and generate experiment reports. Each pipeline stage can also be executed directly from the command line.

## Features

- Dataset intake and format inspection
- Dataset standardization to two-column `time, ppg` recordings
- Signal preprocessing with MAD clipping, detrending, Butterworth filtering, and normalization
- Fixed-duration PPG segmentation
- Signal quality assessment
- Statistical feature extraction
- Random Forest subject identification
- Subject-wise authentication with genuine and impostor trials
- A template-based cosine similarity verification protocol
- Automatic experiment reporting

## Processing stages

The pipeline performs the following steps:

1. Inspect raw CSV recordings and infer subject and session identifiers.
2. Standardize compatible recordings to a common `time, ppg` representation.
3. Clip outliers, remove trends, apply band-pass filtering, and normalize each signal.
4. Divide recordings into fixed-duration segments.
5. Assess segment quality and reject unsuitable segments.
6. Extract statistical and peak-based features from accepted segments.
7. Create train, test, and validation partitions grouped by subject. A session-level split is used when enough sessions are available; otherwise, rows are split within each subject.
8. Train a Random Forest classifier and evaluate subject identification.
9. Generate genuine and impostor authentication trials from held-out samples.
10. Compute authentication metrics, including false acceptance rate, false rejection rate, area under the ROC curve, and equal error rate (EER).
11. Write machine-readable results and Markdown reports.

## Repository Structure

```text
real_ppg/
├── agent/       # Request routing, workflow planning, and agent state
├── common/      # Shared result types
├── evaluation/  # Authentication, protocol checks, and vital-sign analysis
├── pipeline/    # Standardization, preprocessing, features, training, and validation
├── reports/     # Dataset intake and experiment reports
├── tools/       # Tool registry and workflow operations
├── ui/          # Console output
├── config.py
└── dataset_manager.py
scripts/
├── create_cross_session_split.py
├── create_three_way_split.py
├── extract_seeing_red_ppg.py
├── run_random_forest.py
└── smoke_test.py
```

Private datasets and generated experiment outputs are not included.

## Dataset

Participant datasets are intentionally excluded from the public repository because they contain research PPG recordings and are not redistributable. The pipeline is designed to operate on datasets organized in the expected directory structure.

## Installation

Python 3.11 is recommended. Create and activate a virtual environment, then install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the Pipeline

Run the complete Random Forest workflow with a directory of raw PPG CSV files:

```bash
python scripts/run_random_forest.py \
  --dataset-dir path/to/ppg-recordings \
  --output-dir outputs/run-001 \
  --split-mode auto \
  --seed 42
```

`--split-mode auto` selects a session-level split when every subject has at least three sessions. Otherwise, it uses a row-level split grouped by subject. The command runs intake, standardization, preprocessing, feature extraction, splitting, training, validation, authentication evaluation, and report generation.

## Authentication Protocol

The authentication workflow supports a subject-wise outer split that assigns disjoint subjects to the training, test, and validation partitions. A `StandardScaler` is fitted only on the outer training partition and then applied without refitting to the held-out authentication data.

For each held-out subject, samples are ordered chronologically by session and segment number. The first half is used for enrollment and the second half for probes. Enrollment feature vectors are averaged by subject to create templates. Each probe is scored against every enrolled template using cosine similarity, producing genuine and impostor trials.

The evaluator sweeps thresholds from `-1` to `1`. For each threshold, it calculates the false acceptance rate (FAR), false rejection rate (FRR), and balanced accuracy. It reports the approximate equal error rate (EER), the corresponding threshold, FAR and FRR at EER, and ROC AUC.

## Results

Performance depends on the dataset and experimental configuration. The pipeline automatically generates reports containing dataset counts, split details, identification accuracy, authentication metrics, and protocol limitations. No benchmark values are hardcoded into the repository.

## Limitations

- Authentication currently uses handcrafted statistical and peak-based features.
- Deep embedding models are not yet implemented.
- Authentication performance depends on the quality and diversity of available recordings.
- Cross-session evaluation requires datasets containing multiple recording sessions per subject.
- Research datasets are not distributed with this repository.

## Future Work

- Deep learning-based embedding models
- Cross-session and cross-device authentication
- Additional feature extraction techniques
- Automated model selection
- Evaluation on larger public datasets

## License

This project is released under the MIT License. See the LICENSE file for details.

## Citation

If you use this software in academic work, cite the repository and the associated research publication when available.

```bibtex
@software{ml_agent_pipeline,
  title  = {ML Agent Pipeline},
  author = {Asim Shirinov},
  year   = {2026},
  url    = {https://github.com/12asim/ml-agent-pipeline-prototype}
}
```
