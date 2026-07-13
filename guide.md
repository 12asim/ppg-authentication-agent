PPG agent pipeline run guide

Use this like a checklist. Start from the top.

1. Open the main project folder

cd "/Users/asimshirinov/Documents/banavar research/ml-agent-pipeline"

source venv/bin/activate

If you are in the professor-facing repo instead:

cd "/Users/asimshirinov/Documents/banavar research/ml-agent-pipeline-prototype"

source venv/bin/activate


2. Check that the repo is okay

git status --short

Good result:

Nothing prints.

If something prints, it means there are uncommitted changes. That is not always bad, but do not delete or commit random files before checking.


3. Start the AI agent

python -m real_ppg.workflow_agent_controller

Now you are inside the agent.

Useful commands:

help
tools
status
arfina
seeing red
run-active
vital-signs
authentication
three-way-split
train-pipeline
validation-pipeline

To exit:

quit


4. Choose the dataset inside the agent

For Arfina:

arfina

Good output:

OK: Active dataset set to arfina
ACTIVE_DATASET_DIR=data_private/arfina_processed/data

For Seeing Red:

seeing red

Good output:

OK: Active dataset set to seeing_red
ACTIVE_DATASET_DIR=data_private/seeing_red_agent_ready/data


5. Check the dataset status

Inside the agent:

status

This checks what the active dataset is and what outputs already exist.


6. Show the available tools

Inside the agent:

tools

Say:

The agent has tools for dataset selection, preprocessing, splitting, training, validation, vital signs, and authentication.


7. Run the main PPG pipeline

Inside the agent:

run-active

This runs the main PPG workflow:

standardization
preprocessing
segmentation
quality checks
feature extraction
model comparison

If this already ran before, do not rerun it during the demo unless he asks.


8. Run vital-sign extraction

Inside the agent:

vital-signs

This estimates heart rate and pulse interval features from PPG segments.


9. Run authentication evaluation

Inside the agent:

authentication

This creates genuine and impostor identity trials.

It reports:

FAR
FRR
EER
AUC


10. Run the 60/20/20 split

Inside the agent:

three-way-split

This creates:

train_features.csv
test_features.csv
validation_features.csv

Meaning:

60% train
20% test
20% validation


11. Run the training pipeline

Inside the agent:

train-pipeline

This trains multiple models on the 60% training split.

It compares them on the 20% test split.

It saves the best model.

Models:

Random Forest
Logistic Regression
LDA
SVM
KNN
Decision Tree


12. Run the validation pipeline

Inside the agent:

validation-pipeline

This loads the saved best model.

It runs the final untouched 20% validation split.

It does not retrain the model.


13. Normal full workflow order

If running everything:

status
run-active
vital-signs
authentication
three-way-split
train-pipeline
validation-pipeline

If run-active was already done:

three-way-split
train-pipeline
validation-pipeline


14. Full Arfina workflow

Start the agent:

python -m real_ppg.workflow_agent_controller

Then type:

arfina
status
three-way-split
train-pipeline
validation-pipeline


15. Full Seeing Red workflow

Start the agent:

python -m real_ppg.workflow_agent_controller

Then type:

seeing red
status
three-way-split
train-pipeline
validation-pipeline


16. Arfina saved results

Go to main repo:

cd "/Users/asimshirinov/Documents/banavar research/ml-agent-pipeline"
source venv/bin/activate

Show Arfina split:

cat outputs_private/active_runs/arfina_processed_data/pipeline_60_20_20/three_way_split_report.md

Show Arfina train result:

grep -A 10 "## Best model" outputs_private/active_runs/arfina_processed_data/train_pipeline/train_pipeline_report.md

Show Arfina validation result:

grep -A 5 "## Validation result" outputs_private/active_runs/arfina_processed_data/validation_pipeline/validation_pipeline_report.md

Known Arfina result:

Total rows: 495
Train rows: 298
Test rows: 95
Validation rows: 102
Best model: Random Forest
Test accuracy: 0.93684
Validation accuracy: 0.89216


17. Seeing Red saved results

Go to main repo:

cd "/Users/asimshirinov/Documents/banavar research/ml-agent-pipeline"
source venv/bin/activate

Show Seeing Red split:

cat outputs_private/active_runs/seeing_red_agent_ready_data/pipeline_60_20_20_mixed_sessions/three_way_split_report.md

Show Seeing Red train result:

grep -A 10 "## Best model" outputs_private/active_runs/seeing_red_agent_ready_data/train_pipeline_mixed_sessions/train_pipeline_report.md

Show Seeing Red validation result:

grep -A 5 "## Validation result" outputs_private/active_runs/seeing_red_agent_ready_data/validation_pipeline_mixed_sessions/validation_pipeline_report.md

Known Seeing Red result:

Total rows: 510
Train rows: 305
Test rows: 102
Validation rows: 103
Best model: Random Forest
Test accuracy: 0.61765
Validation accuracy: 0.78641


20. What each command means

arfina

Switches the active dataset to Arfina.

seeing red

Switches the active dataset to Seeing Red.

status

Checks the active dataset and existing outputs.

tools

Shows the tools the agent can use.

run-active

Runs the main PPG processing pipeline.

vital-signs

Extracts heart rate and pulse interval features.

authentication

Runs authentication-style evaluation.

three-way-split

Creates 60% train, 20% test, and 20% validation files.

train-pipeline

Trains models on the 60% split and compares them on the 20% test split.

validation-pipeline

Evaluates the saved best model on the final untouched 20% validation split.


21. What to say during the demo

Say:

I finished the 60/20/20 workflow. The agent can create the split, train multiple models, choose the best model using the test set, and validate the saved model on the final untouched 20%.

Say:

I added dataset switching to the agent, so I can type “arfina” or “seeing red,” and the agent switches the active dataset.

Say:

For Arfina, Random Forest was best. Test accuracy was 0.93684 and validation accuracy was 0.89216.

Say:

For Seeing Red, I mixed all sessions together but kept the subject IDs correct. Random Forest was best again. Test accuracy was 0.61765 and validation accuracy was 0.78641.

Say:

The pipeline works on both datasets. Arfina performs better. Seeing Red is harder, but the same workflow still runs end to end.


22. Important limitation

Say:

For Arfina, this is segment-level validation because there is one detected session per subject. The validation rows are held out and untouched, but this does not prove cross-session or different-day generalization.

For Seeing Red, sessions were mixed together while keeping subject IDs correct.


23. If something breaks

Do not rerun random stuff.

Say:

The outputs are already saved, so I can show the reports directly.

Then use the saved result commands from sections 16 and 17.


24. VAMP-Diff / CapnoBase status

Say:

I checked the VAMP-Diff repo. It has the model code and dataset loader, but not the actual CSV data files. The loader expects CapnoBase-style *_signal.csv files with pleth_y and co2_y columns. I emailed Fatemeh to ask for the data folder.


25. Best demo path

Open GitHub professor repo.
Show README.
Open terminal.
Run git status --short.
Start agent.
Type tools.
Type arfina.
Type status.
Explain three-way-split, train-pipeline, validation-pipeline.
Show saved Arfina reports.
Type seeing red.
Type status.
Show saved Seeing Red reports.
Explain limitation.
Mention VAMP-Diff data is missing.
Ask what dataset he wants next.


26. Short explanation of the AI-agent design

Say:

The agent has a controlled tool layer. The AI decides which project tool to use, but the actual actions are limited to project tools like dataset selection, preprocessing, splitting, training, and validation. This makes the agent more reliable while still letting it control most of the workflow.
