# First Baseline PPG Results

## What was completed

I created the first full baseline pipeline for the processed PPG CSV files:

1. Load raw PPG CSV files
2. Preprocess signals
3. Segment signals
4. Run segment quality check
5. Extract baseline statistical, peak, and frequency features
6. Train and compare baseline ML models
7. Generate model comparison outputs

## Dataset used

The current dataset is Arfina's processed PPG data. The files are signal-level CSV files with no headers. Each file contains time and PPG values.

The current feature table contains:

- 443 feature rows
- 46 labels/classes
- 18 numeric features

## First baseline result

The best baseline model was Random Forest.

Approximate result:

- Accuracy: 0.895
- F1 macro: 0.861
- Precision macro: 0.883
- Recall macro: 0.873

## Important limitation

These results are first-pass sanity-check results only.

The current label logic uses the file number as the subject ID. This still needs to be confirmed with Arfina/Banavar.

Also, the current train/test split is segment-based. This means segments from the same recording may appear in both training and testing. That can make the result look better than it really is.

Before treating the result as research-valid, I need to confirm:

1. Whether file numbers are true subject IDs
2. What R0 means in the filename
3. Whether there are multiple recordings/sessions per subject
4. What evaluation protocol should be used for authentication
5. Whether identification, verification, or both should be tested

## Next step

The next serious step is to improve the evaluation protocol so the model is not tested in a way that gives inflated results.