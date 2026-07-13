# Dataset Label Confirmation

Arfina confirmed that the file numbers in the processed PPG dataset represent subject IDs. For example, `001` corresponds to subject 1 and `002` corresponds to subject 2.

She also confirmed that `R0` represents the recording/session for that subject. In this dataset, only `R0` is available for each subject, and there are no additional rounds such as `R1` or `R2`.

There is no separate label file because the subject ID and recording/session information are encoded directly in the filename, such as:

```text
001_R0_PPG.csv