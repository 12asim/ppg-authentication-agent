# Arfina Pipeline Review

## File reviewed

Reference notebook:

`reference_private/arfina_pipeline/BIMDC_Pytorch_CVT_LSTM_CONVMix_PPG_authentication.ipynb`

This notebook is kept private and should not be committed to GitHub.

## Big picture

Arfina's notebook is a full PPG biometric authentication pipeline, not just preprocessing.

The rough flow is:

1. Load PPG data
2. Preprocess signals
3. Reassign subject IDs
4. Segment signals
5. Check segment quality
6. Generate scalograms
7. Split train/test data
8. Train deep learning models
9. Enroll users
10. Test authentication performance

## Data loading

The notebook appears to be written for BIDMC-style CSV files.

It expects PPG data from a column called `PLETH`.

This is different from the processed `data.zip` files I inspected, which have no headers and only two columns:

- time
- PPG value

So the loader will need to be adapted for my current `data_private/arfina_processed/data/*.csv` files.

## Preprocessing steps

The preprocessing section appears to do the following:

1. Detrend the signal
2. Remove motion artifacts / outliers
3. Apply a bandpass filter
4. Optionally smooth the signal
5. Resample the signal
6. Normalize the signal

This means preprocessing is used to clean the PPG signal before segmentation and model training.

## Segmentation

After preprocessing, the signal is split into smaller fixed-length windows.

This is important because the model does not train on one full long signal directly. It trains on smaller signal segments.

## Segment quality check

The notebook checks whether signal segments are valid PPG segments.

It uses frequency/power information to decide whether a segment is good or bad.

Bad segments are removed before model training.

## Scalogram generation

The notebook converts signal segments into scalograms.

This means the model is not using simple hand-made features only. It turns each signal segment into an image-like time-frequency representation.

Pipeline idea:

PPG segment -> scalogram -> deep learning model

## Model training

The notebook trains deep learning authentication models.

The main model appears to combine:

- CvT
- LSTM
- ConvMixer

This is different from my Agent v2, which currently compares traditional ML models on feature tables.

## Authentication logic

The notebook includes enrollment and authentication.

Enrollment means the system stores a template/embedding for each user.

Authentication means a new signal is compared against the claimed user's stored template.

## Important difference from my current Agent v2

My Agent v2 currently works on feature-table data:

CSV/Excel -> features + label -> model comparison

Arfina's notebook works more like:

PPG signal -> preprocessing -> segmentation -> scalogram -> deep learning authentication

So the next job is not to copy the notebook blindly. The next job is to rebuild the useful parts cleanly.

## Next steps

1. Keep Arfina's notebook private and unchanged.
2. Adapt only the data loading/preprocessing part first.
3. Build a clean loader for my current processed CSV files.
4. Run preprocessing on one file.
5. Plot raw vs preprocessed signal.
6. Apply preprocessing to all 46 files.
7. Then decide whether to use hand-made features or scalograms.
8. Later connect this cleaned pipeline to the agent system.

## Basic preprocessing test on processed CSV files

I adapted the preprocessing idea to my processed CSV files and tested it on sample files 001, 003, and 041.

The script runs successfully and creates raw-vs-preprocessed plots. It removes slow baseline drift, but some files show large spikes or edge artifacts after filtering. File 003 especially shows that not every file behaves the same.

Conclusion: preprocessing technically works, but it is not enough by itself. The next important step is segmentation and segment-quality checking before using the data for model training.