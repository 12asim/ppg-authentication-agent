from pathlib import Path
import argparse
import json
import math

import cv2
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_value):
    path = Path(path_value).expanduser()

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def relative_path(path_value):
    path = Path(path_value)

    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def clean_float(value, digits=5):
    if value is None:
        return None

    try:
        value = float(value)
    except Exception:
        return None

    if not math.isfinite(value):
        return None

    return round(value, digits)


def extract_luma_ppg_from_video(video_path, output_csv_path, crop_fraction=0.80):
    video_path = Path(video_path)
    output_csv_path = Path(output_csv_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0 or not math.isfinite(fps):
        fps = 30.0

    frame_count_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    times = []
    ppg_values = []

    frame_index = 0

    while True:
        success, frame_bgr = cap.read()

        if not success:
            break

        height, width = frame_bgr.shape[:2]

        # Use a centered crop to avoid dark borders / compression artifacts.
        crop_fraction_clamped = max(0.1, min(1.0, crop_fraction))
        crop_h = int(height * crop_fraction_clamped)
        crop_w = int(width * crop_fraction_clamped)

        y0 = max(0, (height - crop_h) // 2)
        x0 = max(0, (width - crop_w) // 2)

        roi = frame_bgr[y0:y0 + crop_h, x0:x0 + crop_w]

        # OpenCV frame order is BGR.
        blue = roi[:, :, 0].astype(float)
        green = roi[:, :, 1].astype(float)
        red = roi[:, :, 2].astype(float)

        # Luma approximation. Seeing Red describes using LUMA values.
        luma = 0.114 * blue + 0.587 * green + 0.299 * red

        ppg_value = float(np.mean(luma))
        time_s = frame_index / fps

        times.append(time_s)
        ppg_values.append(ppg_value)

        frame_index += 1

    cap.release()

    if len(ppg_values) < 10:
        raise ValueError(f"Too few frames extracted from {video_path}")

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    out_df = pd.DataFrame(
        {
            "time": times,
            "ppg": ppg_values,
        }
    )

    out_df.to_csv(output_csv_path, index=False)

    duration_seconds = times[-1] - times[0] if len(times) > 1 else 0.0

    return {
        "source_video": relative_path(video_path),
        "output_csv": relative_path(output_csv_path),
        "fps": clean_float(fps),
        "reported_frame_count": frame_count_reported,
        "extracted_frame_count": len(ppg_values),
        "duration_seconds": clean_float(duration_seconds),
        "ppg_mean": clean_float(np.mean(ppg_values)),
        "ppg_std": clean_float(np.std(ppg_values)),
        "ppg_min": clean_float(np.min(ppg_values)),
        "ppg_max": clean_float(np.max(ppg_values)),
    }


def find_video_files(videos_root):
    videos_root = Path(videos_root)

    allowed_suffixes = {".mp4", ".mov", ".m4v", ".avi"}

    rows = []

    subject_dirs = sorted(
        [path for path in videos_root.iterdir() if path.is_dir()]
    )

    for subject_dir in subject_dirs:
        subject_id = subject_dir.name

        video_files = sorted(
            [
                path for path in subject_dir.iterdir()
                if path.is_file() and path.suffix.lower() in allowed_suffixes
            ]
        )

        for session_index, video_path in enumerate(video_files):
            session_id = f"R{session_index}"

            rows.append(
                {
                    "subject_id": subject_id,
                    "session_id": session_id,
                    "video_path": video_path,
                }
            )

    return rows


def extract_dataset(
    videos_root,
    output_root,
    metadata_path,
    crop_fraction=0.80,
    max_videos=None,
    overwrite=False,
):
    videos_root = resolve_path(videos_root)
    output_root = resolve_path(output_root)
    metadata_path = resolve_path(metadata_path)

    if not videos_root.exists():
        raise FileNotFoundError(f"Videos root not found: {videos_root}")

    video_rows = find_video_files(videos_root)

    if max_videos is not None:
        video_rows = video_rows[:max_videos]

    output_root.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    failed_rows = []

    for index, row in enumerate(video_rows, start=1):
        subject_id = row["subject_id"]
        session_id = row["session_id"]
        video_path = row["video_path"]

        output_csv_path = output_root / f"{subject_id}_{session_id}.csv"

        print(f"[{index}/{len(video_rows)}] {video_path} -> {output_csv_path}")

        if output_csv_path.exists() and not overwrite:
            try:
                existing_df = pd.read_csv(output_csv_path)
                extracted_frame_count = len(existing_df)
            except Exception:
                extracted_frame_count = None

            metadata_rows.append(
                {
                    "subject_id": subject_id,
                    "session_id": session_id,
                    "source_video": relative_path(video_path),
                    "output_csv": relative_path(output_csv_path),
                    "status": "skipped_exists",
                    "fps": None,
                    "reported_frame_count": None,
                    "extracted_frame_count": extracted_frame_count,
                    "duration_seconds": None,
                    "ppg_mean": None,
                    "ppg_std": None,
                    "ppg_min": None,
                    "ppg_max": None,
                    "message": "output already exists",
                }
            )

            continue

        try:
            stats = extract_luma_ppg_from_video(
                video_path=video_path,
                output_csv_path=output_csv_path,
                crop_fraction=crop_fraction,
            )

            metadata_rows.append(
                {
                    "subject_id": subject_id,
                    "session_id": session_id,
                    "source_video": stats["source_video"],
                    "output_csv": stats["output_csv"],
                    "status": "ok",
                    "fps": stats["fps"],
                    "reported_frame_count": stats["reported_frame_count"],
                    "extracted_frame_count": stats["extracted_frame_count"],
                    "duration_seconds": stats["duration_seconds"],
                    "ppg_mean": stats["ppg_mean"],
                    "ppg_std": stats["ppg_std"],
                    "ppg_min": stats["ppg_min"],
                    "ppg_max": stats["ppg_max"],
                    "message": "",
                }
            )

        except Exception as error:
            failed_rows.append(
                {
                    "subject_id": subject_id,
                    "session_id": session_id,
                    "source_video": relative_path(video_path),
                    "status": "failed",
                    "message": str(error),
                }
            )

            metadata_rows.append(
                {
                    "subject_id": subject_id,
                    "session_id": session_id,
                    "source_video": relative_path(video_path),
                    "output_csv": relative_path(output_csv_path),
                    "status": "failed",
                    "fps": None,
                    "reported_frame_count": None,
                    "extracted_frame_count": None,
                    "duration_seconds": None,
                    "ppg_mean": None,
                    "ppg_std": None,
                    "ppg_min": None,
                    "ppg_max": None,
                    "message": str(error),
                }
            )

    metadata_df = pd.DataFrame(metadata_rows)
    metadata_df.to_csv(metadata_path, index=False)

    ok_count = int((metadata_df["status"] == "ok").sum())
    skipped_count = int((metadata_df["status"] == "skipped_exists").sum())
    failed_count = int((metadata_df["status"] == "failed").sum())

    result = {
        "success": failed_count == 0,
        "message": "Seeing Red video-to-PPG extraction completed.",
        "videos_root": relative_path(videos_root),
        "output_root": relative_path(output_root),
        "metadata_path": relative_path(metadata_path),
        "video_count": len(video_rows),
        "ok_count": ok_count,
        "skipped_count": skipped_count,
        "failed_count": failed_count,
        "subject_count": int(metadata_df["subject_id"].nunique()) if len(metadata_df) else 0,
        "session_count": int(len(metadata_df[["subject_id", "session_id"]].drop_duplicates())) if len(metadata_df) else 0,
    }

    print(json.dumps(result, indent=2))

    return result


def main():
    parser = argparse.ArgumentParser(description="Extract PPG CSV files from Seeing Red smartphone videos.")

    parser.add_argument(
        "--videos-root",
        required=True,
        help="Path to Seeing Red videos folder.",
    )

    parser.add_argument(
        "--output-root",
        default="data_private/seeing_red_extracted/data",
        help="Output folder for extracted PPG CSV files.",
    )

    parser.add_argument(
        "--metadata-path",
        default="data_private/seeing_red_extracted/metadata.csv",
        help="Metadata CSV output path.",
    )

    parser.add_argument(
        "--crop-fraction",
        type=float,
        default=0.80,
        help="Centered frame crop fraction used for luma extraction.",
    )

    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional limit for testing.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing extracted CSV files.",
    )

    args = parser.parse_args()

    extract_dataset(
        videos_root=args.videos_root,
        output_root=args.output_root,
        metadata_path=args.metadata_path,
        crop_fraction=args.crop_fraction,
        max_videos=args.max_videos,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
