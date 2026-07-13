# Full Real PPG Pipeline Run

## What worked

I created and ran a one-command real PPG pipeline.

The pipeline performs:

1. Preprocessing
2. Segmentation
3. Segment quality checking
4. Feature extraction
5. Baseline model comparison
6. Evaluation protocol checking

## Output summary

- Raw PPG files processed: 46
- Total segments created: 539
- Good segments after quality check: 443
- Rejected segments: 96
- Feature rows: 443
- Labels/classes: 46
- Features used: 18

## Baseline model result

The best baseline model was Random Forest.

- Accuracy: 0.8947
- F1 macro: 0.8612
- Precision macro: 0.8833
- Recall macro: 0.8721

## Important limitation

This result should not be treated as final authentication performance.

The protocol check found only one session, R0, for each subject/file. Because of this, a session-based train/test split is not possible with the current processed dataset alone.

The current model result is a segment-level sanity check. It may be inflated because segments from the same recording can appear in both training and testing.

## Next research questions

1. Are the file numbers true subject IDs?
2. What does R0 mean?
3. Are there other sessions besides R0?
4. Is there a separate label file?
5. Should the task be identification, verification, or both?
6. What evaluation protocol should be used for final authentication results?