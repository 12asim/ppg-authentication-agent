from pathlib import Path
import argparse
import json
import re

import pandas as pd

try:
    from real_ppg.reports import dataset_intake
except ModuleNotFoundError:
    import dataset_intake


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def relative_path(path):
    path = Path(path)

    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_project_path(path):
    path = Path(str(path))

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def safe_name(value, default="unknown"):
    if value is None or pd.isna(value):
        value = default

    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))
    value = value.strip("_")

    return value or default


def truthy(value):
    if isinstance(value, bool):
        return value

    if value is None or pd.isna(value):
        return False

    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def standardize_one_ppg_file(row, output_data_dir):
    source_path = resolve_project_path(row["file_path"])

    if not source_path.exists():
        return {
            "success": False,
            "source_file": relative_path(source_path),
            "message": "Source file does not exist.",
        }

    try:
        df, header_detected = dataset_intake.read_csv_with_header_detection(source_path)
    except Exception as error:
        return {
            "success": False,
            "source_file": relative_path(source_path),
            "message": f"Could not read source CSV: {error}",
        }

    time_column = row.get("time_column")
    signal_column = row.get("signal_column")

    if time_column not in df.columns or signal_column not in df.columns:
        if df.shape[1] < 2:
            return {
                "success": False,
                "source_file": relative_path(source_path),
                "message": "Could not find time/signal columns.",
            }

        time_column = df.columns[0]
        signal_column = df.columns[1]

    clean_df = pd.DataFrame(
        {
            "time": pd.to_numeric(df[time_column], errors="coerce"),
            "ppg": pd.to_numeric(df[signal_column], errors="coerce"),
        }
    ).dropna()

    subject_id = safe_name(row.get("subject_id"), default=source_path.stem)
    session_id = safe_name(row.get("session_id"), default="R0")

    output_data_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_data_dir / f"{subject_id}_{session_id}_PPG.csv"
    clean_df.to_csv(output_path, index=False, header=False)

    return {
        "success": True,
        "source_file": relative_path(source_path),
        "output_file": relative_path(output_path),
        "subject_id": subject_id,
        "session_id": session_id,
        "row_count": int(len(clean_df)),
        "header_detected": bool(header_detected),
        "time_column": str(time_column),
        "signal_column": str(signal_column),
    }


def standardize_dataset_from_manifest(manifest_path, output_dir):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        return {
            "success": False,
            "manifest_path": relative_path(manifest_path),
            "message": "Manifest file does not exist.",
        }

    required_columns = {
        "file_path",
        "subject_id",
        "session_id",
        "time_column",
        "signal_column",
        "compatible",
    }

    manifest_df = pd.read_csv(manifest_path, dtype=str)
    missing_columns = sorted(required_columns - set(manifest_df.columns))

    if missing_columns:
        return {
            "success": False,
            "manifest_path": relative_path(manifest_path),
            "message": f"Manifest is missing required columns: {missing_columns}",
        }

    output_dir = Path(output_dir)
    output_data_dir = output_dir / "data"

    results = []

    for _, row in manifest_df.iterrows():
        if truthy(row.get("compatible")):
            results.append(standardize_one_ppg_file(row, output_data_dir))
        else:
            results.append(
                {
                    "success": False,
                    "source_file": row.get("file_path"),
                    "message": "Skipped because compatible is false.",
                }
            )

    successful = [item for item in results if item.get("success")]
    failed = [item for item in results if not item.get("success")]

    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "standardization_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False)

    subject_ids = sorted({item["subject_id"] for item in successful})
    session_ids = sorted({item["session_id"] for item in successful})

    dataset_info = {
        "source_manifest": relative_path(manifest_path),
        "output_dir": relative_path(output_dir),
        "output_data_dir": relative_path(output_data_dir),
        "standardized_file_count": len(successful),
        "failed_file_count": len(failed),
        "subject_count": len(subject_ids),
        "session_ids": session_ids,
        "format": "No-header CSV files with two columns: time, ppg",
    }

    dataset_info_path = output_dir / "dataset_info.json"
    dataset_info_path.write_text(json.dumps(dataset_info, indent=2))

    return {
        "success": len(successful) > 0,
        "message": "Dataset standardization completed.",
        "source_manifest": relative_path(manifest_path),
        "output_dir": relative_path(output_dir),
        "output_data_dir": relative_path(output_data_dir),
        "summary_path": relative_path(summary_path),
        "dataset_info_path": relative_path(dataset_info_path),
        "standardized_file_count": int(len(successful)),
        "failed_file_count": int(len(failed)),
        "subject_count": int(len(subject_ids)),
        "session_ids": session_ids,
        "format": "No-header CSV files with two columns: time, ppg",
        "failed_preview": failed[:5],
    }


def print_json(data):
    print(json.dumps(data, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(description="Standardize compatible PPG files from a manifest.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    standardize_parser = subparsers.add_parser("standardize")
    standardize_parser.add_argument("manifest_path")
    standardize_parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    if args.command == "standardize":
        result = standardize_dataset_from_manifest(
            manifest_path=args.manifest_path,
            output_dir=args.output_dir,
        )

        print_json(result)


if __name__ == "__main__":
    main()
