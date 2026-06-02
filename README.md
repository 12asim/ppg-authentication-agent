# ML Agent Pipeline Prototype

Prototype for an AI-agent-controlled machine learning workflow for future PPG data processing and biometric authentication research.

## Current Status

This project is not a full PPG pipeline yet.  
It currently uses sample datasets to test data loading, dataset combining, model comparison, and report generation.

## Features

### Agent v1
- Load CSV data
- Train a Random Forest classifier
- Calculate accuracy
- Generate confusion matrix
- Save JSON results
- Generate Markdown report
- Test basic tool-selection flow
- Optional Gemini tool chooser

### Agent v2
- Load CSV and Excel files
- Combine datasets by rows when columns match
- Merge split-feature datasets using a shared ID column
- Run multiple classification models
- Compare model accuracy
- Select the best model
- Save JSON and Markdown reports

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate