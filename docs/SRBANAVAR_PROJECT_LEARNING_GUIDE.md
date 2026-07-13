# SRBANAVAR PPG AI Agent Project — Learning Guide

This guide is for understanding the whole project from zero. Read it like a map, then use the practice tasks at the end to prove you actually understand it.

## 0. What this project is

This project is an **AI-assisted machine learning pipeline for PPG biometric research**.

PPG means **photoplethysmography**. It is the kind of light-based signal used by wearables and sensors to measure blood-volume changes. In simple terms: a sensor shines light into skin, the reflected light changes as blood pulses, and that changing signal becomes a waveform.

The project goal is not just “train one model.” The goal is to build an **agent-controlled research workflow** that can:

1. choose an active dataset,
2. inspect whether the dataset is usable,
3. standardize messy raw files into a common format,
4. preprocess the PPG signal,
5. cut the signal into smaller windows called segments,
6. remove bad-quality segments,
7. extract numerical features from each segment,
8. train multiple machine learning models,
9. compare model performance,
10. run train/validation or 60/20/20 workflows,
11. run authentication-style evaluation,
12. generate an experiment report.

That is why this is more than a normal ML script. It is closer to a **research assistant pipeline**.

## 1. Repo structure and discipline

There are two repos. Do not mix their jobs.

### Dev repo: `ml-agent-pipeline`

This is where messy work happens.

Use it for:

- debugging,
- experiments,
- comments,
- LangChain/Gemini/Ollama testing,
- rough workflow changes,
- private outputs,
- learning notes.

This repo can have experimental branches like:

```bash
langchain-intent-router
```

### Professor-facing repo: `ml-agent-pipeline-prototype`

This is the clean repo for Dr. Banavar.

Use it for:

- stable milestones,
- clean source code,
- professional README/docs,
- no private datasets,
- no private outputs,
- no random junk.

Never copy these into the professor repo:

```text
data_private/
outputs_private/
__pycache__/
*.bak
.DS_Store
.ipynb_checkpoints/
```

## 2. The simplest mental model

Imagine the project like a factory.

Raw PPG files go in:

```text
raw dataset files
```

The factory cleans them, cuts them, measures them, trains models, evaluates results, and writes reports:

```text
standardized files
preprocessed files
segments
quality checked segments
feature table
trained/evaluated models
reports
```

The agent/controller is like the front desk. You type commands like:

```text
status
arfina
seeing red
60 20 20 for arfina
authentication
experiment-report
```

The controller decides which tool/function to run.

## 3. The main files

### `real_ppg/workflow_agent_controller.py`

This is the **agent command center**.

It handles:

- startup messages,
- direct commands,
- available tools,
- LLM routing with Gemini/Ollama/manual fallback,
- printing results,
- running selected tools.

Important functions:

```python
def build_runtime_context()
def build_workflow_prompt(user_request)
def choose_plan_with_gemini(user_request)
def choose_plan_with_ollama(user_request)
def choose_plan_with_llm(user_request)
def handle_direct_command(command, verbose)
def run_workflow_plan(plan, verbose=False, planner_used=None, overall_reason=None)
def main()
```

When you run:

```bash
python -m real_ppg.workflow_agent_controller
```

this file starts the interactive agent.

### `real_ppg/tools.py`

This is the **toolbox**. The controller does not do every job itself. It calls tools from this file.

Important tools:

```python
def inspect_active_dataset()
def check_active_dataset_compatibility()
def generate_active_dataset_intake_report()
def generate_active_dataset_manifest()
def standardize_active_dataset()
def preprocess_standardized_active_dataset()
def run_standardized_active_full_pipeline()
def extract_active_vital_signs()
def evaluate_active_authentication()
def set_active_dataset(dataset_name)
def use_arfina_dataset()
def use_seeing_red_dataset()
def create_active_three_way_split()
def run_active_train_pipeline()
def run_active_validation_pipeline()
def generate_active_experiment_report()
def get_pipeline_status()
def recommend_next_step()
```

Think of `tools.py` as the place where simple agent commands become real scripts.

### `real_ppg/standardized_pipeline.py`

This is the **main ML pipeline**.

It does the core PPG processing:

1. estimate sampling rate,
2. choose signal column,
3. segment files,
4. quality-check segments,
5. compute features,
6. train multiple models,
7. save reports/results.

Important functions:

```python
def estimate_sampling_rate(time_values)
def choose_signal_column(df)
def segment_preprocessed_files(...)
def quality_check_segments(output_root)
def compute_features(signal, fs)
def extract_features(output_root)
def train_models(output_root, test_size=0.20)
def run_full_standardized_pipeline(preprocessed_dir, output_root)
```

### `real_ppg/authentication_evaluation.py`

This is the **authentication evaluation** file.

Normal classification asks:

> Which subject is this signal from?

Authentication asks:

> Does this signal match the claimed subject or not?

That means the project creates trials like:

```text
genuine trial: subject claims their real identity
impostor trial: subject claims someone else's identity
```

Important functions:

```python
def load_split_tables(pipeline_root)
def make_models()
def predict_probabilities(model, X)
def build_authentication_trials(...)
def calculate_threshold_metrics(...)
def calculate_model_metrics(...)
def analyze_limitations(...)
def write_authentication_report(...)
def write_limitation_report(...)
def run_authentication_evaluation(...)
```

### `real_ppg/active_experiment_report.py`

This creates the final human-readable report for the active dataset.

Important function:

```python
def generate_active_experiment_report(...)
```

It summarizes things like:

- dataset name,
- subject count,
- segment count,
- good segment count,
- feature rows,
- best model,
- best accuracy,
- authentication output availability.

## 4. What “active dataset” means

The agent works on one active dataset at a time.

Example active datasets:

```text
arfina
seeing_red
```

When you type:

```text
arfina
```

or:

```text
seeing red
```

`tools.set_active_dataset()` changes the current dataset path.

This matters because if the active dataset is wrong, every output goes to the wrong folder. That was the bug you fixed for 60/20/20 commands.

The correct behavior now:

```text
60 20 20 for arfina
```

must produce output under:

```text
outputs_private/active_runs/arfina_processed_data/...
```

and:

```text
60 20 20 for seeing red
```

must produce output under:

```text
outputs_private/active_runs/seeing_red_agent_ready_data/...
```

## 5. The full pipeline in plain English

### Step 1 — Inspect dataset

The project checks what files exist and whether the dataset looks readable.

Question answered:

> Do we have usable files?

### Step 2 — Compatibility check

The project checks whether the dataset has the columns needed for PPG work.

Question answered:

> Does the dataset contain time/signal/subject information or something we can standardize into that?

### Step 3 — Intake report

The project writes a report describing the dataset.

Question answered:

> What did we receive, and what does it look like?

### Step 4 — Manifest

The project creates a structured list of dataset files.

Question answered:

> Which files are part of this dataset?

### Step 5 — Standardization

Raw datasets can have different formats. Standardization converts them into a common project format.

Question answered:

> Can every dataset be represented in a consistent way?

### Step 6 — Preprocessing

PPG signals are noisy. Preprocessing prepares the signal before ML.

This can include cleaning, organizing columns, and producing standardized preprocessed CSV files.

Question answered:

> Is the raw signal ready for segmentation and feature extraction?

### Step 7 — Segmentation

Long PPG recordings are cut into shorter windows.

Example:

```text
one long recording -> many smaller segments
```

Why? Because ML models need rows/examples. Each segment becomes one sample.

Question answered:

> Can we turn recordings into many trainable examples?

### Step 8 — Quality check

Some segments are bad: too noisy, too flat, corrupted, or unusable.

The quality check removes bad segments.

Question answered:

> Which segments are good enough to trust?

### Step 9 — Feature extraction

A machine learning model does not understand a waveform directly unless you use deep learning. Your current pipeline uses classic ML, so it converts each segment into numerical features.

Features are measurements like:

```text
mean
standard deviation
min
max
range
energy
signal statistics
```

Each segment becomes one row in a table:

```text
subject_id | feature_1 | feature_2 | feature_3 | ...
```

Question answered:

> How do we turn signal shape into numbers models can learn from?

### Step 10 — Model training

The project trains models to predict subject identity from features.

Question answered:

> Given this segment's features, who does it most likely belong to?

### Step 11 — Model comparison

Multiple models are trained and compared.

The project has used models such as:

```text
Random Forest
Logistic Regression
LDA
SVM
Decision Tree
KNN
```

Question answered:

> Which model performs best on this dataset?

### Step 12 — 60/20/20 split

This is a three-way split:

```text
60% train
20% validation
20% test
```

Purpose:

- train set: used to fit the model,
- validation set: used to compare/tune choices,
- test set: final held-out evaluation.

Question answered:

> Can we evaluate more honestly than just one train/test split?

### Step 13 — Authentication evaluation

Identification says:

> Which person is this?

Authentication says:

> Is this person who they claim to be?

Authentication creates genuine and impostor trials.

Example:

```text
Genuine: Asim claims Asim, signal belongs to Asim
Impostor: Bob claims Asim, signal belongs to Bob
```

The model produces scores. A threshold decides accept/reject.

Question answered:

> Could this pipeline be used for biometric login-style verification?

### Step 14 — Experiment report

The final report summarizes everything for the active dataset.

Question answered:

> What happened in this experiment, and what were the key results?

## 6. Machine learning basics you need for this project

### Dataset

A dataset is a collection of examples.

In this project, after processing, one example usually means:

```text
one PPG segment from one subject
```

### Label

The label is the answer the model is trying to predict.

For identification:

```text
label = subject_id
```

### Feature

A feature is a number describing the signal.

Example:

```text
mean signal value
signal standard deviation
signal range
```

The model does not magically know what a PPG waveform means. You give it features.

### Training

Training means the model learns patterns from examples.

Example:

```text
features -> subject_id
```

### Testing

Testing means checking the model on examples it did not train on.

If you test on the same data used for training, you are fooling yourself.

### Accuracy

Accuracy means:

```text
correct predictions / total predictions
```

If accuracy is 0.90, that means 90% of predictions were correct.

But accuracy alone is not always enough. In biometric authentication, false accepts and false rejects matter too.

### Confusion matrix

A confusion matrix shows what the model predicted versus the true label.

It helps answer:

> Which subjects are being confused with which other subjects?

### Overfitting

Overfitting means the model memorized the training data instead of learning general patterns.

A model can look great on training data and fail on new data. That is fake success.

### Validation

Validation is a middle set used before final testing.

It helps answer:

> Which model/settings should we choose?

### Test set

The test set should be treated like the final exam.

Do not keep looking at it and changing the model repeatedly. That turns the test set into another validation set.

## 7. What each ML model roughly means

### Random Forest

A Random Forest is many decision trees voting together.

Strengths:

- strong baseline,
- handles nonlinear patterns,
- works well without huge tuning.

Weaknesses:

- less interpretable than one tree,
- can still overfit if careless.

### Decision Tree

A Decision Tree is a flowchart of if/else rules.

Example:

```text
if feature_1 > 0.5, go left
else, go right
```

Strengths:

- easy to understand,
- fast.

Weaknesses:

- can overfit badly.

### Logistic Regression

Despite the name, it is used for classification.

It draws linear boundaries between classes.

Strengths:

- simple,
- explainable,
- good baseline.

Weaknesses:

- may fail if patterns are highly nonlinear.

### LDA

Linear Discriminant Analysis tries to find linear separations between classes.

Strengths:

- simple,
- useful when classes separate cleanly.

Weaknesses:

- makes assumptions about data distribution.

### SVM

Support Vector Machine tries to find a decision boundary with a strong margin.

Strengths:

- can work well on medium-sized feature datasets,
- strong classifier.

Weaknesses:

- can be sensitive to scaling/settings,
- probability outputs may need calibration.

### KNN

K-Nearest Neighbors predicts based on nearby examples.

Strengths:

- simple idea,
- can work when similar signals cluster together.

Weaknesses:

- can be slow,
- sensitive to feature scaling,
- weak if features are noisy.

## 8. Current milestone results

You completed both datasets to 15/15 pipeline status.

### Arfina

```text
Subjects: 46
Segments: 539
Good segments: 495
Feature rows: 495
Best model: Decision Tree
Best accuracy: 0.89899
Status: 15/15 complete
```

### Seeing Red

```text
Subjects: 14
Segments: 512
Good segments: 510
Feature rows: 510
Best model: Random Forest
Best accuracy: 0.823529
Status: 15/15 complete
```

Do not oversell these results. They are promising pipeline results, not final scientific proof.

## 9. Commands you should know cold

Start the agent:

```bash
python -m real_ppg.workflow_agent_controller
```

Inside the agent:

```text
help
tools
status
arfina
seeing red
60 20 20 for arfina
60 20 20 for seeing red
authentication
experiment-report
quit
```

Check source functions:

```bash
grep -Rni "def " real_ppg/workflow_agent_controller.py real_ppg/tools.py real_ppg/standardized_pipeline.py real_ppg/authentication_evaluation.py real_ppg/active_experiment_report.py
```

Compile code:

```bash
python -m compileall real_ppg
```

Check git cleanliness:

```bash
git status --short
```

## 10. How to study the project without lying to yourself

Do not just read files top to bottom like a zombie. Use this method.

### Pass 1 — Trace one command

Pick this command:

```text
experiment-report
```

Trace it:

```text
workflow_agent_controller.py
-> handle_direct_command()
-> tools.generate_active_experiment_report()
-> active_experiment_report.generate_active_experiment_report()
-> output markdown report
```

Write this trace in your own words.

### Pass 2 — Trace the 60/20/20 command

Trace:

```text
60 20 20 for arfina
```

You should understand:

- how the dataset is detected,
- how active dataset is switched,
- which tool runs,
- where output is written.

### Pass 3 — Trace the full pipeline

Trace:

```text
standardize -> preprocess -> segment -> quality check -> features -> train models -> reports
```

You should be able to explain what each output file means.

### Pass 4 — Trace authentication

Trace:

```text
authentication
```

You should understand:

- genuine trial,
- impostor trial,
- probability score,
- threshold,
- false accept,
- false reject,
- model metrics.

## 11. Practice tasks

### Task 1 — Explain to a non-CS person

Write a 10-sentence explanation of the project without using the words “pipeline,” “model,” or “feature.”

If you cannot do that, you do not understand it yet.

### Task 2 — Draw the workflow

Create a simple ASCII diagram:

```text
raw data -> standardized data -> preprocessed data -> segments -> good segments -> features -> models -> reports
```

Then add file/function names under each arrow.

### Task 3 — Change one harmless thing

In dev repo only, change a printed message in the agent. Run it. Confirm you understand where the message came from. Then restore it.

### Task 4 — Inspect features

Open a generated features CSV from `outputs_private` and answer:

- How many rows?
- What is one row?
- Which column is the label?
- Which columns are features?

### Task 5 — Compare models

Open the model comparison report and answer:

- Which model won?
- Which model lost?
- How big is the gap?
- Is the winner obviously trustworthy or just slightly better?

### Task 6 — Authentication explanation

Explain the difference between:

```text
identification
verification/authentication
```

Use your own words, not ChatGPT words.

### Task 7 — Find one limitation

Read the authentication limitation report and write one paragraph explaining the biggest weakness.

Examples:

- too few subjects,
- too few sessions,
- train/test split not subject-independent,
- possible dataset bias,
- signal quality problems,
- limited external validation.

## 12. What you still need to learn next

You should study these topics in order:

1. Python file structure and imports,
2. Pandas DataFrames,
3. NumPy arrays,
4. signal preprocessing basics,
5. train/test/validation split,
6. classification metrics,
7. Random Forest / Decision Tree / Logistic Regression / SVM / KNN,
8. biometric authentication metrics,
9. experiment reporting,
10. clean Git workflow.

## 13. Questions you must be able to answer Dr. Banavar

You should be ready for these:

1. What is the input to your system?
2. What is the output?
3. What does the agent control?
4. What does standardization do?
5. What does preprocessing do?
6. What is a segment?
7. What makes a segment good or bad?
8. What features are extracted?
9. Which models are compared?
10. What does accuracy mean here?
11. What is the difference between identification and authentication?
12. Why use 60/20/20?
13. What are the current results for Arfina and Seeing Red?
14. What are the limitations?
15. What is the next research step?

If you cannot answer these without looking, you are not ready to present.

## 14. Next research steps

Good next steps:

1. improve documentation,
2. verify preprocessing matches Arfina's intended preprocessing more closely,
3. make model comparison more rigorous,
4. add more authentication metrics,
5. create cleaner professor-facing result summaries,
6. test on more datasets,
7. make the agent safer when commands are ambiguous,
8. separate experimental LangChain routing from stable direct commands,
9. write a short research statement/report around the completed milestone.

## 15. The honest status

You do not have a finished research project yet.

You have a working end-to-end prototype milestone.

That is a big deal. But now you need to understand it deeply enough to defend it.

The code running is not enough. You need to know why it runs, what each step means, and where it can fail.
