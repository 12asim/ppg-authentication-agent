# Agent v2 Understanding

## Purpose
Agent v2 tests Banavar’s next steps using sample data.

## Main Abilities
- Load CSV files
- Load Excel files
- Combine datasets by rows
- Merge datasets by ID
- Run multiple classification models
- Compare accuracy
- Select best model
- Save JSON and Markdown reports

## Important Concepts
- concat = add rows vertically
- merge = add columns horizontally by matching ID
- X = input features
- y = target label
- id = identifier, not a model feature
- label = answer the model predicts

## Current Limitation
The sample dataset is small and fake. Accuracy is only used to test workflow behavior, not real model performance.

## Research Connection
This prepares the agent for real PPG datasets. Later, PPG features will become X, and person ID or authentication label will become y.
