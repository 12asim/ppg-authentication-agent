BANAVAR FULL PROJECT DEMO GUIDE

1. Open repo

https://github.com/12asim/ml-agent-pipeline-prototype


2. Open main repo in terminal

cd "/Users/asimshirinov/Documents/banavar research/ml-agent-pipeline"
source venv/bin/activate


3. Start agent

python -m real_ppg.workflow_agent_controller


4. Full Arfina demo

arfina
run-active
60 20 20 split
train pipeline
validation pipeline
show arfina summary


5. Full Seeing Red demo

seeing red
run-active
60 20 20 split
train pipeline
validation pipeline
show seeing red summary


6. Faster demo if run-active was already done

arfina
60 20 20 split
train pipeline
validation pipeline
show arfina summary

seeing red
60 20 20 split
train pipeline
validation pipeline
show seeing red summary


7. Best short demo flow

arfina
60 20 20 split
train pipeline
validation pipeline
show arfina summary


8. What each stage means

run-active

Converts PPG files into usable feature rows.

60 20 20 split

Splits feature rows into 60% train, 20% test, 20% validation.

train pipeline

Trains models on 60%, compares them on 20% test, and saves the best model.

validation pipeline

Loads the saved best model and evaluates it on the final untouched 20%.

show summary

Prints the clean final result.


9. Expected Arfina summary

Subjects: 46
Feature rows: 495
Split: 298 train, 95 test, 102 validation
Best model: Random Forest
Test accuracy: 0.93684
Validation accuracy: 0.89216


10. Expected Seeing Red summary

Subjects: 14
Feature rows: 510
Split: 305 train, 102 test, 103 validation
Best model: Random Forest
Test accuracy: 0.61765
Validation accuracy: 0.78641


11. Important thing to say

The full project has two stages. First, run-active converts PPG data into feature rows. Then the 60/20/20 workflow splits those feature rows, trains models, selects the best model on the test set, and validates it on the final untouched validation set.


12. If he asks for details

show arfina report

show seeing red report


13. End

quit