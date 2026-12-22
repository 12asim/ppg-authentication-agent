# ppg-authentication-agent

Can you tell who someone is from their pulse? Kind of, yes.

PPG is the light sensor signal a smartwatch uses to read your heart rate. Everyone's looks a little different. This project takes raw recordings, cleans them up, and tests how well they work as an ID.

Summer 2026 research project with Professor Mahesh Banavar at Clarkson University.

## How it works

1. Clean the signal: clip outliers, remove drift, keep 0.7 to 4 Hz, which is about where a heartbeat lives.
2. Cut it into 10 second pieces and throw out the bad ones.
3. Turn each piece into a few numbers, like its spread, its shape and how often it peaks.
4. Ask two questions:
   - **Who is this?** A random forest picks a person.
   - **Is this really them?** Average a few pieces into a template, then compare new pieces to it with cosine similarity.

It writes a report at the end with the accuracy, the error rates and what the results do and don't prove.

## Running it

Needs Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_random_forest.py --dataset-dir path/to/recordings --output-dir outputs/run-001
```

Recordings are CSV files with a time column and a signal column, named like `1_R1_PPG.csv` (person 1, recording 1). Give it at least a minute and a half per recording, or there won't be enough to split into train, test and validation.

There's also a small assistant that runs the same steps from plain English, using a local model through Ollama:

```bash
python -m real_ppg.agent.workflow_agent_controller
```

## Before you trust the numbers

- By default, training and testing use different parts of the same recordings, with a gap in between. That's easier than recognizing someone on a different day.
- To test on people the model has never seen, add `--split-mode subject`. Only the "is this really them?" part means anything there.
- The features are handmade. A neural network might do better. I haven't tried it here.
- The recordings are private research data, so they're not in this repo.

## License

MIT
