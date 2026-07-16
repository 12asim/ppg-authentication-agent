from pathlib import Path
import argparse
import json
import re
from collections import Counter

import pandas as pd

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_EXTENSIONS = {".csv"}


def relative_path(path):
    path = Path(path)

    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def clean_float(value, digits=6):
    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if pd.isna(value):
        return None

    return round(value, digits)


def looks_numeric(value):
    try:
        float(str(value))
        return True
    except ValueError:
        return False


def find_dataset_files(dataset_dir):
    dataset_dir = Path(dataset_dir)

    return sorted(
        path
        for path in dataset_dir.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
    )


def count_file_types(files):
    counts = Counter(path.suffix.lower() or "no_extension" for path in files)
    return dict(counts)


def infer_subject_session_from_name(path):
    name = Path(path).stem

    patterns = [
        r"^(?P<subject>\d+)_R(?P<session>\d+)_PPG$",
        r"^S(?P<subject>\d+)_R(?P<session>\d+)$",
        r"sub(?:ject)?[_-]?(?P<subject>\d+)",
        r"participant[_-]?(?P<subject>\d+)",
        r"user[_-]?(?P<subject>\d+)",
        r"person[_-]?(?P<subject>\d+)",
    ]

    subject_id = None
    session_id = None

    for pattern in patterns:
        match = re.search(pattern, name, re.IGNORECASE)

        if not match:
            continue

        subject_id = match.group("subject")

        if "session" in match.groupdict() and match.group("session") is not None:
            session_id = f"R{match.group('session')}"

        break

    if session_id is None:
        for pattern in [
            r"(?:session|sess|trial|round)[_-]?(?P<session>\d+)",
            r"_R(?P<session>\d+)",
        ]:
            match = re.search(pattern, name, re.IGNORECASE)

            if match:
                session_id = f"R{match.group('session')}"
                break

    return {
        "subject_id": subject_id,
        "session_id": session_id,
        "could_infer_subject": subject_id is not None,
        "could_infer_session": session_id is not None,
    }


def read_csv_with_header_detection(path, max_rows=None):
    read_kwargs = {}

    if max_rows is not None:
        read_kwargs["nrows"] = max_rows

    df_header = pd.read_csv(path, **read_kwargs)
    numeric_column_names = all(looks_numeric(col) for col in df_header.columns)

    if numeric_column_names:
        df = pd.read_csv(path, header=None, **read_kwargs)
        header_detected = False

        if df.shape[1] == 2:
            df.columns = ["time", "signal"]

        return df, header_detected

    return df_header, True


def estimate_sampling_rate(time_values):
    time_series = pd.to_numeric(pd.Series(time_values), errors="coerce").dropna()

    if len(time_series) < 3:
        return None

    diffs = time_series.diff().dropna()
    diffs = diffs[diffs > 0]

    if diffs.empty:
        return None

    median_dt = float(diffs.median())

    if median_dt <= 0:
        return None

    return 1.0 / median_dt


def looks_like_time_column(values):
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()

    if len(series) < 3:
        return False

    diffs = series.diff().dropna()

    return bool((diffs > 0).mean() > 0.95)


def choose_time_and_signal_columns(df):
    columns = list(df.columns)

    time_col = None
    signal_col = None

    for col in columns:
        col_lower = str(col).lower()

        if col_lower in {"time", "timestamp", "t"} or "time" in col_lower:
            time_col = col
            break

    if time_col is None and looks_like_time_column(df[columns[0]]):
        time_col = columns[0]

    for col in columns:
        if col == time_col:
            continue

        col_lower = str(col).lower()

        if (
            "ppg" in col_lower
            or "signal" in col_lower
            or "pulse" in col_lower
            or col_lower in {"value", "values"}
        ):
            signal_col = col
            break

    if signal_col is None:
        for col in columns:
            if col == time_col:
                continue

            numeric_ratio = pd.to_numeric(df[col], errors="coerce").notna().mean()

            if numeric_ratio > 0.90:
                signal_col = col
                break

    return time_col, signal_col


def inspect_csv_file(path):
    path = Path(path)

    try:
        df, header_detected = read_csv_with_header_detection(path)
    except Exception as error:
        return {
            "success": False,
            "file": relative_path(path),
            "extension": path.suffix.lower(),
            "file_type": "csv",
            "possible_ppg_file": False,
            "reason": f"Could not read CSV file: {error}",
        }

    filename_info = infer_subject_session_from_name(path)

    if df.empty or df.shape[1] < 2:
        return {
            "success": True,
            "file": relative_path(path),
            "extension": path.suffix.lower(),
            "file_type": "csv",
            "possible_ppg_file": False,
            "reason": "File has fewer than 2 columns or no rows.",
            **filename_info,
        }

    time_col, signal_col = choose_time_and_signal_columns(df)

    if time_col is None or signal_col is None:
        return {
            "success": True,
            "file": relative_path(path),
            "extension": path.suffix.lower(),
            "file_type": "csv",
            "header_detected": header_detected,
            "row_count": int(len(df)),
            "column_count": int(df.shape[1]),
            "columns": [str(col) for col in df.columns],
            "possible_ppg_file": False,
            "reason": "Could not identify time and signal columns.",
            **filename_info,
        }

    time_values = pd.to_numeric(df[time_col], errors="coerce")
    signal_values = pd.to_numeric(df[signal_col], errors="coerce")
    valid_rows = int((time_values.notna() & signal_values.notna()).sum())

    duration = clean_float(time_values.max() - time_values.min())
    sampling_rate = clean_float(estimate_sampling_rate(time_values))

    possible_ppg = (
        valid_rows >= 10
        and duration is not None
        and duration > 0
        and sampling_rate is not None
    )

    return {
        "success": True,
        "file": relative_path(path),
        "extension": path.suffix.lower(),
        "file_type": "csv",
        "header_detected": header_detected,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": [str(col) for col in df.columns],
        "possible_ppg_file": bool(possible_ppg),
        "reason": (
            "File has time-like and numeric signal-like columns."
            if possible_ppg
            else "File does not have enough valid time/signal rows."
        ),
        "filename_contains_ppg": "ppg" in path.name.lower(),
        "time_column": str(time_col),
        "signal_column": str(signal_col),
        "valid_numeric_rows": valid_rows,
        "duration_seconds": duration,
        "estimated_sampling_rate_hz": sampling_rate,
        "signal_min": clean_float(signal_values.min()),
        "signal_max": clean_float(signal_values.max()),
        "signal_mean": clean_float(signal_values.mean()),
        **filename_info,
    }


def inspect_file(path):
    path = Path(path)

    if path.suffix.lower() == ".csv":
        return inspect_csv_file(path)

    filename_info = infer_subject_session_from_name(path)

    return {
        "success": True,
        "file": relative_path(path),
        "extension": path.suffix.lower() or "no_extension",
        "file_type": "unsupported",
        "possible_ppg_file": False,
        "reason": "Only CSV files are supported by the current active pipeline.",
        **filename_info,
    }


def summarize_inspections(file_inspections):
    readable_files = [item for item in file_inspections if item.get("success")]
    possible_ppg_files = [item for item in readable_files if item.get("possible_ppg_file")]

    subject_ids = sorted(
        item.get("subject_id")
        for item in possible_ppg_files
        if item.get("subject_id") is not None
    )

    session_ids = sorted(
        {
            item.get("session_id")
            for item in possible_ppg_files
            if item.get("session_id") is not None
        }
    )

    sampling_rates = [
        item.get("estimated_sampling_rate_hz")
        for item in possible_ppg_files
        if item.get("estimated_sampling_rate_hz") is not None
    ]

    durations = [
        item.get("duration_seconds")
        for item in possible_ppg_files
        if item.get("duration_seconds") is not None
    ]

    if not readable_files:
        return {
            "compatibility": "no",
            "reasons": ["No readable files were found."],
            "recommended_next_step": "Check whether the dataset folder path is correct.",
            "possible_ppg_file_count": 0,
            "subject_count": 0,
            "subject_ids_preview": [],
            "session_ids": [],
            "sampling_rate_hz_mean": None,
            "duration_seconds_mean": None,
        }

    if not possible_ppg_files:
        return {
            "compatibility": "no",
            "reasons": ["No files looked like PPG signal files."],
            "recommended_next_step": "Inspect the dataset manually or add a converter for this dataset format.",
            "possible_ppg_file_count": 0,
            "subject_count": 0,
            "subject_ids_preview": [],
            "session_ids": [],
            "sampling_rate_hz_mean": None,
            "duration_seconds_mean": None,
        }

    unique_subjects = sorted(set(subject_ids))

    reasons = [
        "PPG-like CSV files were detected.",
        "Time and signal columns were identified.",
    ]

    if unique_subjects:
        reasons.append("Subject IDs could be inferred from filenames.")
    else:
        reasons.append("Subject IDs were not clearly inferred from filenames.")

    if session_ids:
        reasons.append("Session labels could be inferred from filenames.")
    else:
        reasons.append("Session labels were not clearly inferred from filenames.")

    if sampling_rates:
        reasons.append("Sampling rates could be estimated from time columns.")

    compatibility = (
        "yes"
        if len(possible_ppg_files) >= 2 and len(unique_subjects) >= 2 and sampling_rates
        else "partial"
    )

    return {
        "compatibility": compatibility,
        "reasons": reasons,
        "recommended_next_step": (
            "Standardize these files into the current PPG pipeline format."
            if compatibility == "yes"
            else "Standardize filenames/metadata before running the current PPG pipeline."
        ),
        "possible_ppg_file_count": int(len(possible_ppg_files)),
        "subject_count": int(len(unique_subjects)),
        "subject_ids_preview": unique_subjects[:10],
        "session_ids": session_ids,
        "sampling_rate_hz_mean": clean_float(sum(sampling_rates) / len(sampling_rates)) if sampling_rates else None,
        "duration_seconds_mean": clean_float(sum(durations) / len(durations)) if durations else None,
    }


def inspect_dataset_folder(dataset_dir, max_files=25):
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.exists():
        return {
            "success": False,
            "dataset_dir": relative_path(dataset_dir),
            "message": "Dataset folder does not exist.",
        }

    if not dataset_dir.is_dir():
        return {
            "success": False,
            "dataset_dir": relative_path(dataset_dir),
            "message": "Dataset path is not a folder.",
        }

    files = find_dataset_files(dataset_dir)
    file_type_counts = count_file_types(files)
    supported_files = [path for path in files if path.suffix.lower() in SUPPORTED_EXTENSIONS]
    inspected_files = [inspect_file(path) for path in supported_files[:max_files]]
    summary = summarize_inspections(inspected_files)

    return {
        "success": True,
        "dataset_dir": relative_path(dataset_dir),
        "total_files": int(len(files)),
        "supported_files": int(len(supported_files)),
        "file_type_counts": file_type_counts,
        "first_files": [relative_path(path) for path in files[:10]],
        "inspected_file_count": int(len(inspected_files)),
        "compatibility": summary["compatibility"],
        "compatibility_reasons": summary["reasons"],
        "recommended_next_step": summary["recommended_next_step"],
        "possible_ppg_file_count": summary["possible_ppg_file_count"],
        "subject_count": summary["subject_count"],
        "subject_ids_preview": summary["subject_ids_preview"],
        "session_ids": summary["session_ids"],
        "sampling_rate_hz_mean": summary["sampling_rate_hz_mean"],
        "duration_seconds_mean": summary["duration_seconds_mean"],
        "inspected_files": inspected_files,
        "inspected_files_preview": inspected_files[:10],
    }


def safe_dataset_name(dataset_dir):
    dataset_dir = Path(dataset_dir)

    if dataset_dir.name.lower() == "data" and dataset_dir.parent.name:
        name = f"{dataset_dir.parent.name}_data"
    else:
        name = dataset_dir.name

    return re.sub(r"[^A-Za-z0-9_-]+", "_", name) or "dataset"


def build_markdown_report(result):
    lines = [
        "# Dataset intake report",
        "",
        "## Summary",
        "",
        f"- Dataset folder: `{result.get('dataset_dir')}`",
        f"- Total files: {result.get('total_files')}",
        f"- Supported files: {result.get('supported_files')}",
        f"- Compatibility: {result.get('compatibility')}",
        f"- Possible PPG files: {result.get('possible_ppg_file_count')}",
        f"- Subject count: {result.get('subject_count')}",
        f"- Session IDs: {', '.join(result.get('session_ids', [])) if result.get('session_ids') else 'not clearly detected'}",
        f"- Mean sampling rate: {result.get('sampling_rate_hz_mean')} Hz",
        f"- Mean duration: {result.get('duration_seconds_mean')} seconds",
        "",
        "## File types",
        "",
    ]

    for extension, count in result.get("file_type_counts", {}).items():
        lines.append(f"- {extension}: {count}")

    lines.extend([
        "",
        "## Compatibility reasons",
        "",
    ])

    for reason in result.get("compatibility_reasons", []):
        lines.append(f"- {reason}")

    lines.extend([
        "",
        "## Recommended next step",
        "",
        result.get("recommended_next_step", "No recommendation available."),
        "",
        "## Inspected file preview",
        "",
        "| File | Type | Possible PPG | Subject | Session | Sampling rate | Duration |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])

    for item in result.get("inspected_files_preview", [])[:10]:
        lines.append(
            "| "
            f"`{item.get('file')}` | "
            f"{item.get('file_type')} | "
            f"{item.get('possible_ppg_file')} | "
            f"{item.get('subject_id')} | "
            f"{item.get('session_id')} | "
            f"{item.get('estimated_sampling_rate_hz')} | "
            f"{item.get('duration_seconds')} |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- This report uses automatic file and filename inspection.",
        "- Subject and session labels are inferred from filenames when possible.",
        "- A compatibility result of yes means the files look usable, not that the biometric evaluation is valid.",
        "- Unsupported dataset formats may need a custom converter before entering the current PPG pipeline.",
        "",
    ])

    return "\n".join(lines)


def generate_dataset_intake_report(dataset_dir, max_files=25, output_path=None):
    result = inspect_dataset_folder(dataset_dir, max_files=max_files)

    if not result.get("success"):
        return result

    if output_path is None:
        output_path = PROJECT_ROOT / config.OUTPUTS_PRIVATE_DIR / "dataset_intake" / f"{safe_dataset_name(dataset_dir)}_{config.INTAKE_REPORT_FILENAME}"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_markdown_report(result))

    return {
        "success": True,
        "message": "Dataset intake report generated.",
        "report_path": relative_path(output_path),
        **result,
    }


def generate_dataset_manifest(dataset_dir, max_files=100, output_path=None):
    result = inspect_dataset_folder(dataset_dir=dataset_dir, max_files=max_files)

    if not result.get("success"):
        return result

    rows = []

    for item in result.get("inspected_files", []):
        if not item.get("possible_ppg_file"):
            continue

        rows.append(
            {
                "file_path": item.get("file"),
                "file_type": item.get("file_type"),
                "subject_id": item.get("subject_id"),
                "session_id": item.get("session_id"),
                "time_column": item.get("time_column"),
                "signal_column": item.get("signal_column"),
                "sampling_rate_hz": item.get("estimated_sampling_rate_hz"),
                "duration_seconds": item.get("duration_seconds"),
                "row_count": item.get("row_count"),
                "valid_numeric_rows": item.get("valid_numeric_rows"),
                "header_detected": item.get("header_detected"),
                "filename_contains_ppg": item.get("filename_contains_ppg"),
                "compatible": item.get("possible_ppg_file"),
            }
        )

    columns = [
        "file_path",
        "file_type",
        "subject_id",
        "session_id",
        "time_column",
        "signal_column",
        "sampling_rate_hz",
        "duration_seconds",
        "row_count",
        "valid_numeric_rows",
        "header_detected",
        "filename_contains_ppg",
        "compatible",
    ]

    manifest_df = pd.DataFrame(rows, columns=columns)

    if output_path is None:
        output_path = PROJECT_ROOT / config.OUTPUTS_PRIVATE_DIR / "dataset_intake" / f"{safe_dataset_name(dataset_dir)}_{config.MANIFEST_FILENAME}"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(output_path, index=False)

    if manifest_df.empty:
        subject_count = 0
        session_ids = []
        sampling_rate_mean = None
        duration_mean = None
    else:
        subject_count = int(manifest_df["subject_id"].dropna().nunique())
        session_ids = sorted(manifest_df["session_id"].dropna().unique().tolist())
        sampling_rate_mean = clean_float(manifest_df["sampling_rate_hz"].dropna().mean())
        duration_mean = clean_float(manifest_df["duration_seconds"].dropna().mean())

    return {
        "success": True,
        "message": "Dataset manifest generated.",
        "dataset_dir": result.get("dataset_dir"),
        "manifest_path": relative_path(output_path),
        "manifest_row_count": int(len(manifest_df)),
        "compatibility": result.get("compatibility"),
        "possible_ppg_file_count": result.get("possible_ppg_file_count"),
        "subject_count": subject_count,
        "session_ids": session_ids,
        "sampling_rate_hz_mean": sampling_rate_mean,
        "duration_seconds_mean": duration_mean,
        "recommended_next_step": "Use this manifest as the structured input for dataset standardization.",
    }


def print_json(data):
    print(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Dataset intake and PPG compatibility checker.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("dataset_dir")
    inspect_parser.add_argument("--max-files", type=int, default=25)

    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("dataset_dir")
    report_parser.add_argument("--max-files", type=int, default=25)
    report_parser.add_argument("--output-path", default=None)

    manifest_parser = subparsers.add_parser("manifest")
    manifest_parser.add_argument("dataset_dir")
    manifest_parser.add_argument("--max-files", type=int, default=100)
    manifest_parser.add_argument("--output-path", default=None)

    args = parser.parse_args()

    if args.command == "inspect":
        result = inspect_dataset_folder(args.dataset_dir, max_files=args.max_files)

    elif args.command == "report":
        result = generate_dataset_intake_report(
            args.dataset_dir,
            max_files=args.max_files,
            output_path=args.output_path,
        )

    elif args.command == "manifest":
        result = generate_dataset_manifest(
            args.dataset_dir,
            max_files=args.max_files,
            output_path=args.output_path,
        )

    print_json(result)


if __name__ == "__main__":
    main()
