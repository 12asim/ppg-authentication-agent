# ML Agent Pipeline

Small practice project for learning AI-agent-controlled machine learning workflows.

This prototype uses a simple dataset to test the structure of an agent-driven pipeline before adapting the same idea to PPG data processing and biometric authentication.

## Current Features

- Load CSV data
- Train a Random Forest classifier
- Generate predictions
- Calculate accuracy
- Create a confusion matrix
- Save results to JSON
- Generate a short report
- Test basic agent-style tool selection
- Test an LLM tool chooser using Gemini

## Current Status

This is a learning prototype. It is not yet a real PPG pipeline.

The purpose is to understand the workflow structure first:

user request -> agent chooses tool -> Python function runs -> output/report saved

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the simple local agent:

```bash
python3 main.py
```

Try commands such as:

```text
run pipeline
show accuracy
show report
predict students
quit
```

## Optional Gemini Agent

The Gemini version requires a `GEMINI_API_KEY` stored locally in a `.env` file.

Example `.env` format:

```text
GEMINI_API_KEY=your_key_here
```

Run it from the project root:

```bash
PYTHONPATH=examples python3 examples/llm_tool_agent.py
```

Do not commit `.env` or API keys.

## Next Step

Adapt the workflow toward PPG-style data:

load data -> preprocess signal -> extract features -> compare models -> generate report
