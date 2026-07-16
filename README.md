# ML Agent Pipeline

An AI-assisted machine learning pipeline for Photoplethysmography (PPG) authentication research.

This project automates the complete workflow from raw PPG recordings to model training, evaluation, and experiment reporting. It is being developed as part of Summer 2026 undergraduate research under Dr. Mahesh Banavar at Clarkson University.

---

## Features

- Standardized dataset ingestion
- Signal preprocessing
  - MAD clipping
  - Detrending
  - Butterworth filtering
- PPG segmentation
- Signal quality assessment
- Feature extraction
- Train / Test / Validation splitting
- Multiple machine learning models
- Automated model comparison
- Independent validation pipeline
- Experiment report generation
- LLM-powered workflow agent

---

## Supported Models

- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression
- Linear Discriminant Analysis (LDA)

---

## Pipeline

```text
Raw PPG Dataset
        │
        ▼
Dataset Standardization
        │
        ▼
Signal Preprocessing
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
Train / Test / Validation Split
        │
        ▼
Model Training
        │
        ▼
Model Comparison
        │
        ▼
Validation
        │
        ▼
Experiment Report
```

---

## AI Workflow Agent

The project includes an LLM-powered workflow agent capable of:

- Running the complete PPG pipeline
- Selecting appropriate pipeline tools
- Managing datasets
- Training and evaluating models
- Generating experiment reports
- Monitoring workflow progress

---

## Current Capabilities

- End-to-end PPG authentication pipeline
- Automated preprocessing and feature extraction
- Three-way dataset splitting
- Model training and evaluation
- Independent validation
- Experiment tracking and reporting
- Multiple split strategies for research experiments
- Modular architecture for future datasets

---

## Current Baseline Results (Arfina Dataset)

Best Model: **Random Forest**

| Metric | Accuracy |
|---------|----------|
| Train | **96.31%** |
| Test | **93.68%** |
| Validation | **87.25%** |

Controlled experiments investigating overlap and alternative split strategies are maintained separately from the baseline pipeline.

---

## Project Structure

```
real_ppg/
├── agent/            # LLM workflow agent
├── pipeline/         # Core ML pipeline
├── preprocessing/    # Signal preprocessing
├── feature_extraction/
├── models/
├── reports/
├── tools/
└── utils/
```

---

## Future Work

- Deep learning models
- Multi-session authentication datasets
- Additional feature extraction methods
- Expanded experiment automation
- Real-time PPG authentication
- Public benchmark datasets

---

## Research

This repository serves as the primary development repository for the PPG authentication research project.

A separate, cleaned prototype repository is maintained for sharing polished milestones and project deliverables.
