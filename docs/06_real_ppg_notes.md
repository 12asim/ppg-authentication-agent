## Real PPG data inspection

Arfina shared processed PPG CSV files. The dataset contains 46 CSV files. Each file has two columns without headers: time and PPG signal value. The first inspected file has 939 rows and covers about 67 seconds. The estimated sampling interval is about 0.071429 seconds, giving roughly 14 Hz sampling rate.

This data is signal-level data, not a feature table. The next step is to load and plot the signals, then understand preprocessing and feature extraction before applying classification models.

## Real PPG next step

The processed files are signal-level CSVs with no headers. Each file contains time and PPG values. The next step is to build a real PPG inspection script that summarizes all files and plots sample signals before preprocessing or feature extraction.

- Real data has no headers
- Each file contains time + PPG
- 46 CSV files total
- Average recording length is about 66 seconds
- Data is signal-level, not feature-table data
- Need preprocessing + feature extraction before classification

1. What does each file represent — one subject, one recording, or one trial?
2. What does R0 mean in the filename?
3. Are there labels for subject ID/authentication?
4. What preprocessing steps were already applied?
5. What features were used in the current pipeline?