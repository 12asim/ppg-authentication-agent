from pathlib import Path
import re

import pandas as pd

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


FEATURE_FILE = Path(config.OUTPUTS_PRIVATE_DIR) / "real_ppg_features" / config.PPG_SEGMENT_FEATURES_FILENAME
OUTPUT_DIR = Path(config.OUTPUTS_PRIVATE_DIR) / "real_ppg_protocol"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_filename(name):
    """
    Expected examples:
    001_R0_PPG_preprocessed_segment_000.csv
    041_R0_PPG_preprocessed_segment_003.csv
    """
    match = re.match(r"(?P<subject>\d+)_R(?P<session>\d+)_PPG", name)

    if match:
        return match.group("subject"), f"R{match.group('session')}"

    return "unknown", "unknown"


def main():
    df = pd.read_csv(FEATURE_FILE)

    parsed = df["segment_file"].apply(parse_filename)
    df["parsed_subject_id"] = parsed.apply(lambda x: x[0])
    df["parsed_session_id"] = parsed.apply(lambda x: x[1])

    subject_summary = (
        df.groupby("parsed_subject_id")
        .agg(
            segments=("segment_file", "count"),
            sessions=("parsed_session_id", "nunique"),
        )
        .reset_index()
    )

    session_summary = (
        df.groupby(["parsed_subject_id", "parsed_session_id"])
        .agg(segments=("segment_file", "count"))
        .reset_index()
    )

    subject_summary.to_csv(OUTPUT_DIR / "subject_summary.csv", index=False)
    session_summary.to_csv(OUTPUT_DIR / "session_summary.csv", index=False)

    print("Feature rows:", len(df))
    print("Subjects:", df["parsed_subject_id"].nunique())
    print("Sessions:", df["parsed_session_id"].nunique())
    print()
    print("Segments per subject:")
    print(subject_summary["segments"].describe())
    print()
    print("Sessions per subject:")
    print(subject_summary["sessions"].value_counts())
    print()

    subjects_with_multiple_sessions = subject_summary[subject_summary["sessions"] >= 2]

    if len(subjects_with_multiple_sessions) == 0:
        print("Protocol warning:")
        print("No subject appears to have multiple sessions.")
        print("A session-based train/test split is probably not possible with this dataset alone.")
        print()
        print("Current baseline model is only a segment-level sanity check.")
        print("It should not be treated as final authentication performance.")
    else:
        print("Some subjects have multiple sessions.")
        print("A session-based train/test split may be possible.")

    report_path = OUTPUT_DIR / "evaluation_protocol_report.md"

    with open(report_path, "w") as f:
        f.write("# Evaluation Protocol Check\n\n")
        f.write(f"- Feature rows: {len(df)}\n")
        f.write(f"- Subjects: {df['parsed_subject_id'].nunique()}\n")
        f.write(f"- Sessions: {df['parsed_session_id'].nunique()}\n\n")

        f.write("## Main finding\n\n")

        if len(subjects_with_multiple_sessions) == 0:
            f.write(
                "No subject appears to have multiple sessions in the current processed dataset. "
                "This means a true session-based authentication evaluation is probably not possible using this dataset alone.\n\n"
            )
            f.write(
                "The current baseline model should be treated as a segment-level sanity check, "
                "not final research-valid authentication performance.\n\n"
            )
        else:
            f.write(
                "Some subjects appear to have multiple sessions, so a session-based evaluation may be possible.\n\n"
            )

        f.write("## Why this matters\n\n")
        f.write(
            "If segments from the same recording are split between training and testing, "
            "the model may learn recording-specific patterns. This can inflate accuracy.\n\n"
        )

        f.write("## Next step\n\n")
        f.write(
            "Confirm with Arfina/Banavar what the filename numbers and R0 values represent, "
            "and whether additional sessions or subject labels are available.\n"
        )

    print()
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
