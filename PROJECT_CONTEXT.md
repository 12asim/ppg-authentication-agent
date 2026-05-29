# Summer Research 2026 — Dr. Banavar

## Project Description

Design and implementation of an AI agent to execute an end-to-end pipeline to process PPG data. The agent will collect data, perform preprocessing steps, extract vital signs, compare multiple algorithms for authentication, and prepare a report describing the results and interpreting the outputs of the algorithms.

## My Role

Build an AI agent that automates parts of the research pipeline, starting with regression/classification workflows and becoming more complex over time.

## Current Prototype

The current prototype is a small machine learning agent project using a simple student dataset.

It can:

- Load a CSV dataset
- Train a Random Forest classifier
- Evaluate accuracy
- Create a confusion matrix
- Save results
- Generate a short report
- Use a simple agent-style structure to trigger tools
- Use Gemini as an optional LLM tool chooser

## Current Limitations

- The current dataset is a toy dataset
- The current prototype is not connected to real PPG data
- No real dataset details have been provided yet
- No confirmed sampling rate, labels, file format, or authentication algorithms yet

## Next Technical Direction

Move from a toy ML dataset to a PPG-style pipeline.

Target workflow:

load PPG data -> plot raw signal -> filter signal -> detect peaks -> extract features -> train authentication models -> compare results -> generate report
