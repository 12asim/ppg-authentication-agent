# Real PPG Data Notes

## Dataset source

The current pipeline uses processed PPG CSV files derived from the CFISHR dataset. These files were shared as processed signal-level data, not as the original raw fingerprint image stream dataset.

## File structure

The processed dataset contains 46 CSV files. Each file represents one subject and one recording/session.

Example filename:

```text
001_R0_PPG.csv
```

Arfina confirmed that:

* `001`, `002`, `003`, etc. represent subject IDs.
* `001` means subject 1, `002` means subject 2, and so on.
* `R0` represents the recording/session for that subject.
* Only `R0` is available for each subject in this processed dataset.
* There are no additional rounds or sessions such as `R1` or `R2`.
* There is no separate label file because the subject ID and session information are encoded directly in the filename.

## CSV format

The processed CSV files do not have headers. Each row contains two values:

```text
time, ppg
```

The first inspected file had 939 rows and covered about 67 seconds. The estimated sampling interval was about 0.071429 seconds, giving an approximate sampling rate of 14 Hz.

## Interpretation

These files are signal-level PPG data, not feature-table data. This means the data must be processed before model training.

The current pipeline handles this by:

```text
processed PPG CSV files
→ preprocessing
→ segmentation
→ quality checking
→ feature extraction
→ model training
→ evaluation/report generation
```

## Label extraction

The current filename-based label extraction is correct for this processed dataset.

Example:

```text
001_R0_PPG.csv
```

is interpreted as:

```text
subject_id = 001
session = R0
```

## Important limitation

Because the dataset only contains one recording/session per subject, the current model results should not be treated as final authentication performance.

The current random segment train/test split is useful as a pipeline sanity check, but it may mix segments from the same recording across training and testing. A stronger authentication evaluation would require multiple recordings or sessions per subject.