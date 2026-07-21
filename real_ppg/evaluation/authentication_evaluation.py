from pathlib import Path
import argparse
import json
import math

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


NON_FEATURE_COLUMNS = {
    "segment_file",
    "resolved_segment_file",
    "subject_id",
    "session_id",
    "segment_index",
    "split",
    "error",
    "quality_flag",
    "quality_reason",
}

AUTHENTICATION_EXCLUDED_FEATURES = ("min",)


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


def safe_string(value, default="unknown"):
    if value is None:
        return default

    try:
        if pd.isna(value):
            return default
    except Exception:
        pass

    text = str(value).strip()

    if not text:
        return default

    # Avoid subject IDs looking like "1.0"
    if text.endswith(".0"):
        text = text[:-2]

    return text


def load_split_tables(pipeline_root):
    splits_dir = pipeline_root / config.SPLITS_DIR_NAME

    train_path = splits_dir / config.TRAIN_FEATURES_FILENAME
    test_path = splits_dir / config.TEST_FEATURES_FILENAME

    if not train_path.exists():
        raise FileNotFoundError(f"Missing train split: {train_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Missing test split: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if "subject_id" not in train_df.columns or "subject_id" not in test_df.columns:
        raise ValueError("Both split files must contain subject_id.")

    train_df["subject_id"] = train_df["subject_id"].apply(safe_string)
    test_df["subject_id"] = test_df["subject_id"].apply(safe_string)

    if "session_id" in train_df.columns:
        train_df["session_id"] = train_df["session_id"].apply(safe_string)
    else:
        train_df["session_id"] = "unknown"

    if "session_id" in test_df.columns:
        test_df["session_id"] = test_df["session_id"].apply(safe_string)
    else:
        test_df["session_id"] = "unknown"

    return train_df, test_df, train_path, test_path


def get_feature_columns(train_df, test_df):
    common_columns = [col for col in train_df.columns if col in test_df.columns]

    feature_columns = []

    for col in common_columns:
        if col in NON_FEATURE_COLUMNS:
            continue

        train_numeric = pd.to_numeric(train_df[col], errors="coerce")
        test_numeric = pd.to_numeric(test_df[col], errors="coerce")

        if train_numeric.notna().any() and test_numeric.notna().any():
            feature_columns.append(col)

    return feature_columns


def prepare_feature_table(df, feature_columns):
    features = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    valid_mask = features.notna().all(axis=1) & df["subject_id"].notna()
    clean_df = df.loc[valid_mask].copy()
    clean_df[feature_columns] = features.loc[valid_mask]
    return clean_df


def fit_training_scaler(train_df, feature_columns):
    training_features = prepare_feature_table(train_df, feature_columns)
    scaler = StandardScaler()
    scaler.fit(training_features[feature_columns])
    return scaler, training_features


def apply_frozen_scaler(df, feature_columns, scaler):
    scaled_df = df.copy()
    scaled_df[feature_columns] = scaler.transform(df[feature_columns])
    return scaled_df


def split_enrollment_and_probes(subject_df):
    enrollment_parts = []
    probe_parts = []
    insufficient_subjects = []

    for subject_id, group in subject_df.groupby("subject_id", sort=True):
        group = group.copy()
        group["_session_number"] = pd.to_numeric(
            group["session_id"].astype(str).str.extract(r"(\d+)", expand=False),
            errors="coerce",
        ).fillna(float("inf"))
        group["_segment_number"] = pd.to_numeric(
            group.get("segment_index", pd.Series(index=group.index, dtype=float)),
            errors="coerce",
        ).fillna(float("inf"))
        group = group.sort_values(
            ["_session_number", "session_id", "_segment_number"],
            kind="stable",
        ).drop(columns=["_session_number", "_segment_number"])

        if len(group) < 2:
            insufficient_subjects.append(safe_string(subject_id))
            continue

        enrollment_count = max(1, len(group) // 2)
        enrollment_parts.append(group.iloc[:enrollment_count].copy())
        probe_parts.append(group.iloc[enrollment_count:].copy())

    if insufficient_subjects:
        raise ValueError(
            "Each held-out subject needs at least two valid segments for disjoint "
            f"enrollment and probe partitions: {insufficient_subjects}"
        )

    enrollment_df = pd.concat(enrollment_parts, ignore_index=True)
    probe_df = pd.concat(probe_parts, ignore_index=True)
    return enrollment_df, probe_df


def create_enrollment_templates(enrollment_df, feature_columns):
    templates = enrollment_df.groupby("subject_id", sort=True)[feature_columns].mean()
    templates.index = templates.index.astype(str)
    return templates


def cosine_similarity(vector_a, vector_b):
    vector_a = np.asarray(vector_a, dtype=float)
    vector_b = np.asarray(vector_b, dtype=float)
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator == 0:
        return 0.0
    return float(np.clip(np.dot(vector_a, vector_b) / denominator, -1.0, 1.0))


def build_authentication_trials(templates, probe_df, feature_columns):
    rows = []
    enrolled_subjects = templates.index.astype(str).tolist()

    for idx, probe_row in probe_df.iterrows():
        true_subject = safe_string(probe_row["subject_id"])
        probe_vector = probe_row[feature_columns].to_numpy(dtype=float)

        for claimed_subject in enrolled_subjects:
            score = cosine_similarity(probe_vector, templates.loc[claimed_subject].to_numpy(dtype=float))
            genuine = claimed_subject == true_subject
            rows.append(
                {
                    "model": "Cosine Similarity",
                    "segment_file": safe_string(probe_row.get("segment_file"), default=f"probe_row_{idx}"),
                    "session_id": safe_string(probe_row.get("session_id")),
                    "segment_index": safe_string(probe_row.get("segment_index"), default=str(idx)),
                    "true_subject": true_subject,
                    "claimed_subject": claimed_subject,
                    "trial_type": "genuine" if genuine else "impostor",
                    "should_accept": genuine,
                    "score": clean_float(score, digits=8),
                }
            )

    return pd.DataFrame(rows)


def calculate_threshold_metrics(trials_df, threshold_step=0.01):
    rows = []

    model_names = sorted(trials_df["model"].unique().tolist())

    thresholds = np.round(np.arange(-1.0, 1.0 + threshold_step, threshold_step), 6)

    for model_name in model_names:
        model_trials = trials_df[trials_df["model"] == model_name].copy()

        genuine = model_trials[model_trials["should_accept"] == True]
        impostor = model_trials[model_trials["should_accept"] == False]

        genuine_count = len(genuine)
        impostor_count = len(impostor)

        if genuine_count == 0 or impostor_count == 0:
            continue

        for threshold in thresholds:
            accepted = model_trials["score"] >= threshold

            false_rejects = int(((model_trials["should_accept"] == True) & (~accepted)).sum())
            false_accepts = int(((model_trials["should_accept"] == False) & (accepted)).sum())

            frr = false_rejects / genuine_count
            far = false_accepts / impostor_count

            true_accept_rate = 1.0 - frr
            true_reject_rate = 1.0 - far
            balanced_accuracy = (true_accept_rate + true_reject_rate) / 2.0

            rows.append(
                {
                    "model": model_name,
                    "threshold": clean_float(threshold),
                    "genuine_trials": int(genuine_count),
                    "impostor_trials": int(impostor_count),
                    "false_rejects": false_rejects,
                    "false_accepts": false_accepts,
                    "FRR": clean_float(frr),
                    "FAR": clean_float(far),
                    "true_accept_rate": clean_float(true_accept_rate),
                    "true_reject_rate": clean_float(true_reject_rate),
                    "balanced_accuracy": clean_float(balanced_accuracy),
                    "abs_FAR_minus_FRR": clean_float(abs(far - frr)),
                }
            )

    return pd.DataFrame(rows)


def calculate_model_metrics(trials_df, thresholds_df):
    rows = []

    model_names = sorted(trials_df["model"].unique().tolist())

    for model_name in model_names:
        model_trials = trials_df[trials_df["model"] == model_name].copy()
        model_thresholds = thresholds_df[thresholds_df["model"] == model_name].copy()

        if model_thresholds.empty:
            continue

        eer_row = model_thresholds.sort_values(
            ["abs_FAR_minus_FRR", "threshold"],
            ascending=[True, True],
        ).iloc[0]

        y_true = model_trials["should_accept"].astype(int).to_numpy()
        scores = model_trials["score"].astype(float).to_numpy()

        try:
            auc = roc_auc_score(y_true, scores)
        except Exception:
            auc = None

        genuine_scores = model_trials[model_trials["should_accept"] == True]["score"].astype(float)
        impostor_scores = model_trials[model_trials["should_accept"] == False]["score"].astype(float)

        rows.append(
            {
                "model": model_name,
                "EER": clean_float((eer_row["FAR"] + eer_row["FRR"]) / 2.0),
                "EER_threshold": clean_float(eer_row["threshold"]),
                "FAR_at_EER": clean_float(eer_row["FAR"]),
                "FRR_at_EER": clean_float(eer_row["FRR"]),
                "AUC": clean_float(auc),
                "best_balanced_accuracy": clean_float(model_thresholds["balanced_accuracy"].max()),
                "genuine_trials": int(len(genuine_scores)),
                "impostor_trials": int(len(impostor_scores)),
                "mean_genuine_score": clean_float(genuine_scores.mean()),
                "median_genuine_score": clean_float(genuine_scores.median()),
                "mean_impostor_score": clean_float(impostor_scores.mean()),
                "median_impostor_score": clean_float(impostor_scores.median()),
            }
        )

    metrics_df = pd.DataFrame(rows)

    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values(
            ["EER", "AUC"],
            ascending=[True, False],
        )

    return metrics_df


def analyze_limitations(enrollment_df, probe_df):
    enrollment_subjects = sorted(enrollment_df["subject_id"].astype(str).unique().tolist())
    probe_subjects = sorted(probe_df["subject_id"].astype(str).unique().tolist())
    enrollment_sessions = sorted(enrollment_df["session_id"].astype(str).unique().tolist())
    probe_sessions = sorted(probe_df["session_id"].astype(str).unique().tolist())
    shared_sessions = sorted(set(enrollment_sessions) & set(probe_sessions))

    if shared_sessions:
        limitation_level = "same_recording_enrollment_probe"
        allowed_claim = "The pipeline supports template-based authentication using disjoint chronological segments."
        not_allowed_claim = "This does not prove cross-session or real-world biometric authentication."
        reason = "Enrollment and probes are disjoint segments but may come from the same recording session."
    else:
        limitation_level = "cross_session_enrollment_probe"
        allowed_claim = "The pipeline supports template-based cross-session authentication evaluation."
        not_allowed_claim = "External validation is still needed before claiming real-world biometric robustness."
        reason = "Enrollment and probe partitions use different session labels."

    return {
        "limitation_level": limitation_level,
        "allowed_claim": allowed_claim,
        "not_allowed_claim": not_allowed_claim,
        "reason": reason,
        "subject_count": len(enrollment_subjects),
        "tested_subject_count": len(probe_subjects),
        "enrollment_rows": len(enrollment_df),
        "probe_rows": len(probe_df),
        "enrollment_subject_count": len(enrollment_subjects),
        "probe_subject_count": len(probe_subjects),
        "enrollment_subjects": enrollment_subjects,
        "probe_subjects": probe_subjects,
        "enrollment_sessions": enrollment_sessions,
        "probe_sessions": probe_sessions,
        "session_overlap": shared_sessions,
    }


def write_authentication_report(
    report_path,
    metrics_df,
    thresholds_df,
    trials_df,
    limitation,
    output_paths,
    feature_columns,
):
    lines = []

    lines.append("# Authentication-style evaluation report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")

    if metrics_df.empty:
        lines.append("No authentication metrics were generated.")
    else:
        best = metrics_df.iloc[0]

        lines.append(f"- Scorer: {best['model']}")
        lines.append(f"- Approximate EER: {best['EER']}")
        lines.append(f"- EER threshold: {best['EER_threshold']}")
        lines.append(f"- FAR at EER: {best['FAR_at_EER']}")
        lines.append(f"- FRR at EER: {best['FRR_at_EER']}")
        lines.append(f"- AUC: {best['AUC']}")
        lines.append(f"- Genuine trials: {int(best['genuine_trials'])}")
        lines.append(f"- Impostor trials: {int(best['impostor_trials'])}")

    lines.append("")

    lines.append("## Authentication setup")
    lines.append("")
    lines.append(f"- Selected features ({len(feature_columns)}): {feature_columns}")
    lines.append(f"- Excluded features: {list(AUTHENTICATION_EXCLUDED_FEATURES)}")
    lines.append("")
    lines.append(
        "A z-score scaler is fitted using training-subject features only and then frozen. "
        "Held-out subject segments are split chronologically into disjoint enrollment and probe partitions, "
        "and the frozen scaler transforms both partitions. "
        "Each enrolled subject is represented by the mean of their enrollment feature vectors. "
        "Every probe is compared with every stored template, and cosine similarity is the verification score."
    )
    lines.append("")
    lines.append("Decision rule:")
    lines.append("")
    lines.append("```text")
    lines.append("if score >= threshold: accept")
    lines.append("if score < threshold: reject")
    lines.append("```")
    lines.append("")

    lines.append("## Verification metrics")
    lines.append("")
    if not metrics_df.empty:
        lines.append(metrics_df.to_markdown(index=False))
    else:
        lines.append("No verification metrics available.")
    lines.append("")

    lines.append("## Limitation level")
    lines.append("")
    lines.append(f"- Limitation level: `{limitation['limitation_level']}`")
    lines.append(f"- Reason: {limitation['reason']}")
    lines.append(f"- Allowed claim: {limitation['allowed_claim']}")
    lines.append(f"- Not allowed claim: {limitation['not_allowed_claim']}")
    lines.append(f"- Enrollment sessions: {limitation['enrollment_sessions']}")
    lines.append(f"- Probe sessions: {limitation['probe_sessions']}")
    lines.append(f"- Shared session labels: {limitation['session_overlap']}")
    lines.append("")

    lines.append("## Output files")
    lines.append("")
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{relative_path(path)}`")
    lines.append("")

    lines.append("## Important interpretation")
    lines.append("")
    lines.append(
        "This template-based baseline generates genuine and impostor trials and reports FAR, FRR, EER, and AUC. "
        "However, if only one session label is available, the result should not be presented as final real-world biometric validation."
    )
    lines.append("")

    report_path.write_text("\n".join(lines))


def write_limitation_report(report_path, limitation):
    lines = []

    lines.append("# Authentication limitation report")
    lines.append("")
    lines.append(f"- Limitation level: `{limitation['limitation_level']}`")
    lines.append(f"- Reason: {limitation['reason']}")
    lines.append("")
    lines.append("## Dataset/split facts")
    lines.append("")
    lines.append(f"- Subject count: {limitation['subject_count']}")
    lines.append(f"- Enrollment rows: {limitation['enrollment_rows']}")
    lines.append(f"- Probe rows: {limitation['probe_rows']}")
    lines.append(f"- Enrollment subject count: {limitation['enrollment_subject_count']}")
    lines.append(f"- Probe subject count: {limitation['probe_subject_count']}")
    lines.append(f"- Enrollment sessions: {limitation['enrollment_sessions']}")
    lines.append(f"- Probe sessions: {limitation['probe_sessions']}")
    lines.append(f"- Shared session labels: {limitation['session_overlap']}")
    lines.append("")
    lines.append("## Test coverage note")
    lines.append("")
    lines.append("Every enrolled subject has at least one disjoint probe segment.")
    lines.append("")
    lines.append("## Allowed claim")
    lines.append("")
    lines.append(limitation["allowed_claim"])
    lines.append("")
    lines.append("## Not allowed claim")
    lines.append("")
    lines.append(limitation["not_allowed_claim"])
    lines.append("")
    lines.append("## How to move beyond this limitation")
    lines.append("")
    lines.append("- Use multiple sessions per subject.")
    lines.append("- Prefer enrollment and probes from different recording sessions.")
    lines.append("- Use different recordings or collection conditions if available.")
    lines.append("- Validate whether FAR, FRR, and EER remain stable under the harder split.")
    lines.append("")

    report_path.write_text("\n".join(lines))


def run_authentication_evaluation(
    pipeline_root,
    output_dir=None,
    threshold_step=0.01,
    max_impostors_per_segment=None,
    selected_model_names=None,
):
    pipeline_root = resolve_path(pipeline_root)

    if output_dir is None:
        output_dir = pipeline_root / config.AUTHENTICATION_DIR_NAME
    else:
        output_dir = resolve_path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, train_path, test_path = load_split_tables(pipeline_root)

    available_feature_columns = get_feature_columns(train_df, test_df)
    missing_exclusions = [
        feature
        for feature in AUTHENTICATION_EXCLUDED_FEATURES
        if feature not in available_feature_columns
    ]
    if missing_exclusions:
        raise ValueError(f"Configured authentication exclusions are unavailable: {missing_exclusions}")
    feature_columns = [
        feature
        for feature in available_feature_columns
        if feature not in AUTHENTICATION_EXCLUDED_FEATURES
    ]

    if not feature_columns:
        raise ValueError("No usable numeric feature columns found for authentication evaluation.")

    scaler, training_feature_df = fit_training_scaler(train_df, feature_columns)
    held_out_df = prepare_feature_table(test_df, feature_columns)
    enrollment_raw_df, probe_raw_df = split_enrollment_and_probes(held_out_df)
    enrollment_df = apply_frozen_scaler(enrollment_raw_df, feature_columns, scaler)
    probe_df = apply_frozen_scaler(probe_raw_df, feature_columns, scaler)
    templates = create_enrollment_templates(enrollment_df, feature_columns)

    if len(templates) < 2:
        raise ValueError("Authentication evaluation requires at least 2 enrolled subjects.")

    enrollment_keys = set(enrollment_df["segment_file"].astype(str))
    probe_keys = set(probe_df["segment_file"].astype(str))
    overlap = sorted(enrollment_keys & probe_keys)
    if overlap:
        raise ValueError(f"Enrollment/probe leakage detected: {overlap}")

    trials_df = build_authentication_trials(
        templates=templates,
        probe_df=probe_df,
        feature_columns=feature_columns,
    )

    if trials_df.empty:
        raise ValueError("No authentication trials were generated.")

    thresholds_df = calculate_threshold_metrics(
        trials_df,
        threshold_step=threshold_step,
    )

    metrics_df = calculate_model_metrics(
        trials_df,
        thresholds_df,
    )

    model_status_df = pd.DataFrame(
        [{"model": "Cosine Similarity", "status": "ok", "message": "", "trial_count": int(len(trials_df))}]
    )

    limitation = analyze_limitations(enrollment_df, probe_df)

    trials_path = output_dir / "authentication_trials.csv"
    thresholds_path = output_dir / "authentication_thresholds.csv"
    metrics_path = output_dir / "authentication_metrics.csv"
    model_status_path = output_dir / "authentication_model_status.csv"
    templates_path = output_dir / "enrollment_templates.csv"
    enrollment_path = output_dir / "enrollment_features.csv"
    probes_path = output_dir / "probe_features.csv"
    scaler_path = output_dir / "authentication_standard_scaler.joblib"
    scaler_parameters_path = output_dir / "authentication_standard_scaler_parameters.csv"
    report_path = output_dir / "authentication_report.md"
    limitation_report_path = output_dir / "authentication_limitation_report.md"

    trials_df.to_csv(trials_path, index=False)
    thresholds_df.to_csv(thresholds_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    model_status_df.to_csv(model_status_path, index=False)
    templates.reset_index().to_csv(templates_path, index=False)
    enrollment_df.to_csv(enrollment_path, index=False)
    probe_df.to_csv(probes_path, index=False)
    joblib.dump(scaler, scaler_path)
    pd.DataFrame(
        {
            "feature": feature_columns,
            "training_mean": scaler.mean_,
            "training_variance": scaler.var_,
            "training_scale": scaler.scale_,
            "training_rows": len(training_feature_df),
            "training_subjects": training_feature_df["subject_id"].astype(str).nunique(),
        }
    ).to_csv(scaler_parameters_path, index=False)

    output_paths = {
        "authentication trials": trials_path,
        "threshold sweep": thresholds_path,
        "authentication metrics": metrics_path,
        "model status": model_status_path,
        "enrollment templates": templates_path,
        "enrollment features": enrollment_path,
        "probe features": probes_path,
        "training-only standard scaler": scaler_path,
        "standard scaler parameters": scaler_parameters_path,
        "limitation report": limitation_report_path,
    }

    write_limitation_report(limitation_report_path, limitation)

    write_authentication_report(
        report_path=report_path,
        metrics_df=metrics_df,
        thresholds_df=thresholds_df,
        trials_df=trials_df,
        limitation=limitation,
        output_paths=output_paths,
        feature_columns=feature_columns,
    )

    best = metrics_df.iloc[0].to_dict() if not metrics_df.empty else {}

    return {
        "success": True,
        "message": "Authentication-style evaluation completed.",
        "pipeline_root": relative_path(pipeline_root),
        "output_dir": relative_path(output_dir),
        "train_features_path": relative_path(train_path),
        "test_features_path": relative_path(test_path),
        "authentication_trials_path": relative_path(trials_path),
        "authentication_thresholds_path": relative_path(thresholds_path),
        "authentication_metrics_path": relative_path(metrics_path),
        "authentication_report_path": relative_path(report_path),
        "authentication_limitation_report_path": relative_path(limitation_report_path),
        "feature_count": int(len(feature_columns)),
        "authentication_feature_columns": feature_columns,
        "authentication_excluded_features": list(AUTHENTICATION_EXCLUDED_FEATURES),
        "enrollment_templates_path": relative_path(templates_path),
        "enrollment_features_path": relative_path(enrollment_path),
        "probe_features_path": relative_path(probes_path),
        "standard_scaler_path": relative_path(scaler_path),
        "standard_scaler_parameters_path": relative_path(scaler_parameters_path),
        "scaler_training_rows": int(len(training_feature_df)),
        "scaler_training_subject_count": int(training_feature_df["subject_id"].astype(str).nunique()),
        "train_rows": int(len(enrollment_df)),
        "test_rows": int(len(probe_df)),
        "enrollment_rows": int(len(enrollment_df)),
        "probe_rows": int(len(probe_df)),
        "subject_count": int(len(templates)),
        "enrollment_subject_count": int(len(templates)),
        "tested_subject_count": limitation["probe_subject_count"],
        "probe_subject_count": limitation["probe_subject_count"],
        "model_count": 0,
        "successful_model_count": 0,
        "trial_count": int(len(trials_df)),
        "genuine_trials": int(trials_df["should_accept"].astype(bool).sum()),
        "impostor_trials": int((~trials_df["should_accept"].astype(bool)).sum()),
        "limitation_level": limitation["limitation_level"],
        "best_model": best.get("model"),
        "best_EER": clean_float(best.get("EER")),
        "best_EER_threshold": clean_float(best.get("EER_threshold")),
        "best_FAR_at_EER": clean_float(best.get("FAR_at_EER")),
        "best_FRR_at_EER": clean_float(best.get("FRR_at_EER")),
        "best_AUC": clean_float(best.get("AUC")),
        "best_balanced_accuracy": clean_float(best.get("best_balanced_accuracy")),
        "allowed_claim": limitation["allowed_claim"],
        "not_allowed_claim": limitation["not_allowed_claim"],
    }


def main():
    parser = argparse.ArgumentParser(description="Run authentication-style PPG verification evaluation.")

    parser.add_argument(
        "--pipeline-root",
        required=True,
        help="Pipeline output root containing splits/train_features.csv and splits/test_features.csv.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to <pipeline-root>/authentication.",
    )

    parser.add_argument(
        "--threshold-step",
        type=float,
        default=0.01,
        help="Threshold sweep step size.",
    )

    parser.add_argument(
        "--max-impostors-per-segment",
        type=int,
        default=None,
        help="Optional cap on impostor trials per test segment.",
    )

    args = parser.parse_args()

    result = run_authentication_evaluation(
        pipeline_root=args.pipeline_root,
        output_dir=args.output_dir,
        threshold_step=args.threshold_step,
        max_impostors_per_segment=args.max_impostors_per_segment,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
