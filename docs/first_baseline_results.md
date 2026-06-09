# First Real PPG Baseline Results

## Purpose

This document summarizes the first baseline machine-learning run on the processed PPG CSV dataset.

The goal of this run was not to claim final authentication performance. The goal was to confirm that the pipeline can process real PPG signal files end-to-end and produce model results.

## Dataset

The processed dataset contains 46 CSV files. Each file corresponds to one subject and one recording/session.

Arfina confirmed that the filename contains the label information:

```text
001_R0_PPG.csv
```

This is interpreted as:

```text
subject_id = 001
session = R0
```

Only `R0` is available for each subject in the processed dataset.

## Pipeline Steps

The baseline run used the following workflow:

```text
processed PPG CSV files
→ preprocessing
→ segmentation
→ quality checking
→ feature extraction
→ baseline model training
→ evaluation report generation
```

## Feature Table

After preprocessing, segmentation, and quality checking, the pipeline extracted baseline features from the accepted PPG segments.

The feature table contained:

* 443 feature rows
* 46 subject classes
* 18 numeric features

The extracted features included statistical, peak-based, and frequency-based measurements.

## Models Tested

The baseline comparison included:

* Random Forest
* Logistic Regression
* Linear Discriminant Analysis
* K-Nearest Neighbors
* Decision Tree
* Support Vector Machine

## Baseline Results

The first baseline run completed successfully.

Random Forest produced the strongest result in the initial model comparison. This showed that the feature extraction and model-training pipeline was working end-to-end.

## Important Limitation

These results should be treated only as a sanity check.

Because the dataset only contains one recording/session per subject, a random segment-level train/test split can place segments from the same recording in both training and testing. This may make the model look stronger than it would be on a truly independent recording.

Therefore, the baseline results should not be presented as final biometric-authentication performance.

## Interpretation

The first baseline result is useful because it confirms that:

* The processed PPG files can be loaded correctly.
* The filename-based labels are valid.
* The signals can be preprocessed and segmented.
* Quality checking can remove weak segments.
* Features can be extracted from real PPG segments.
* Multiple baseline classifiers can be trained and compared.
* Reports can be generated automatically.

The main remaining issue is evaluation validity. A stronger authentication evaluation would require multiple sessions or recordings per subject.