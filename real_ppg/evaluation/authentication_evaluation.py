from pathlib import Path
import argparse
import json
import math

import numpy as np
import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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


def prepare_xy(train_df, test_df, feature_columns):
    X_train = train_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    X_test = test_df[feature_columns].apply(pd.to_numeric, errors="coerce")

    train_mask = X_train.notna().all(axis=1) & train_df["subject_id"].notna()
    test_mask = X_test.notna().all(axis=1) & test_df["subject_id"].notna()

    X_train = X_train.loc[train_mask].copy()
    X_test = X_test.loc[test_mask].copy()

    train_clean = train_df.loc[train_mask].copy()
    test_clean = test_df.loc[test_mask].copy()

    y_train = train_clean["subject_id"].astype(str)
    y_test = test_clean["subject_id"].astype(str)

    return X_train, X_test, y_train, y_test, train_clean, test_clean


def make_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42,
            class_weight="balanced",
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
            ),
        ),
        "LDA": make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(),
        ),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                probability=True,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=3),
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42,
            class_weight="balanced",
        ),
    }


def filter_models(models, selected_model_names=None):
    if selected_model_names is None:
        return models

    selected_model_names = list(selected_model_names)
    missing_models = [name for name in selected_model_names if name not in models]

    if missing_models:
        raise ValueError(f"Unknown model name(s): {missing_models}")

    return {name: models[name] for name in selected_model_names}


def get_model_classes(model):
    if hasattr(model, "classes_"):
        return list(model.classes_)

    if hasattr(model, "named_steps"):
        final_step = list(model.named_steps.values())[-1]

        if hasattr(final_step, "classes_"):
            return list(final_step.classes_)

    raise ValueError("Model does not expose classes_ after fitting.")


def predict_probabilities(model, X):
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model does not support predict_proba.")

    return model.predict_proba(X)


def build_authentication_trials(model_name, model, X_test, test_clean, y_test, max_impostors_per_segment=None):
    probabilities = predict_probabilities(model, X_test)
    classes = [safe_string(value) for value in get_model_classes(model)]
    class_index = {label: index for index, label in enumerate(classes)}

    all_subjects = sorted(classes)

    rows = []

    for row_number, (idx, true_subject) in enumerate(y_test.items()):
        true_subject = safe_string(true_subject)

        test_row = test_clean.loc[idx]

        segment_file = safe_string(test_row.get("segment_file"), default=f"test_row_{idx}")
        session_id = safe_string(test_row.get("session_id"))
        segment_index = safe_string(test_row.get("segment_index"), default=str(idx))

        # Genuine trial.
        genuine_score = probabilities[row_number, class_index[true_subject]] if true_subject in class_index else 0.0

        rows.append(
            {
                "model": model_name,
                "segment_file": segment_file,
                "session_id": session_id,
                "segment_index": segment_index,
                "true_subject": true_subject,
                "claimed_subject": true_subject,
                "trial_type": "genuine",
                "should_accept": True,
                "score": clean_float(genuine_score, digits=8),
            }
        )

        impostor_subjects = [subject for subject in all_subjects if subject != true_subject]

        if max_impostors_per_segment is not None and len(impostor_subjects) > max_impostors_per_segment:
            rng = np.random.default_rng(seed=42 + row_number)
            impostor_subjects = sorted(
                rng.choice(
                    impostor_subjects,
                    size=max_impostors_per_segment,
                    replace=False,
                ).tolist()
            )

        for claimed_subject in impostor_subjects:
            score = probabilities[row_number, class_index[claimed_subject]]

            rows.append(
                {
                    "model": model_name,
                    "segment_file": segment_file,
                    "session_id": session_id,
                    "segment_index": segment_index,
                    "true_subject": true_subject,
                    "claimed_subject": claimed_subject,
                    "trial_type": "impostor",
                    "should_accept": False,
                    "score": clean_float(score, digits=8),
                }
            )

    return pd.DataFrame(rows)


def calculate_threshold_metrics(trials_df, threshold_step=0.01):
    rows = []

    model_names = sorted(trials_df["model"].unique().tolist())

    thresholds = np.round(np.arange(0.0, 1.0 + threshold_step, threshold_step), 6)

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


def analyze_limitations(train_df, test_df):
    train_subjects = sorted(train_df["subject_id"].astype(str).unique().tolist())
    test_subjects = sorted(test_df["subject_id"].astype(str).unique().tolist())

    missing_test_subjects = sorted(set(train_subjects) - set(test_subjects))
    missing_train_subjects = sorted(set(test_subjects) - set(train_subjects))

    has_session_column = "session_id" in train_df.columns and "session_id" in test_df.columns

    if has_session_column:
        train_sessions = sorted(train_df["session_id"].astype(str).unique().tolist())
        test_sessions = sorted(test_df["session_id"].astype(str).unique().tolist())
        all_sessions = sorted(set(train_sessions) | set(test_sessions))

        # Label overlap alone is not leakage, because R5 can exist for different subjects.
        session_label_overlap = sorted(set(train_sessions) & set(test_sessions))

        train_subject_sessions = set(
            zip(train_df["subject_id"].astype(str), train_df["session_id"].astype(str))
        )
        test_subject_sessions = set(
            zip(test_df["subject_id"].astype(str), test_df["session_id"].astype(str))
        )

        # This is the real leakage check.
        subject_session_overlap = sorted(train_subject_sessions & test_subject_sessions)

    else:
        train_sessions = []
        test_sessions = []
        all_sessions = []
        session_label_overlap = []
        subject_session_overlap = []

    if not has_session_column or len(all_sessions) <= 1:
        limitation_level = "segment_level_baseline_only"
        allowed_claim = "The pipeline can run authentication-style verification using held-out segments."
        not_allowed_claim = "This does not prove cross-session or real-world biometric authentication."
        reason = "Only one session label is available, so the split is segment-level."

    elif subject_session_overlap:
        limitation_level = "same_subject_session_overlap"
        allowed_claim = "The pipeline can run authentication-style verification, but train/test data share at least one subject-session recording."
        not_allowed_claim = "This does not prove independent cross-session authentication."
        reason = "Train and test splits share at least one identical (subject_id, session_id) pair."

    else:
        limitation_level = "cross_session_evaluation"
        allowed_claim = "The split supports cross-session authentication-style evaluation because train and test do not share subject-session recordings."
        not_allowed_claim = "External validation is still needed before claiming real-world biometric robustness."
        reason = "Train and test splits do not share any identical (subject_id, session_id) pair."

    return {
        "limitation_level": limitation_level,
        "allowed_claim": allowed_claim,
        "not_allowed_claim": not_allowed_claim,
        "reason": reason,
        "subject_count": len(train_subjects),
        "tested_subject_count": len(test_subjects),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_subject_count": len(train_subjects),
        "test_subject_count": len(test_subjects),
        "session_count": len(all_sessions),
        "train_session_count": len(train_sessions),
        "test_session_count": len(test_sessions),
        "session_overlap_count": len(session_label_overlap),
        "subject_session_overlap_count": len(subject_session_overlap),
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "missing_test_subjects": missing_test_subjects,
        "missing_train_subjects": missing_train_subjects,
        "train_sessions": train_sessions,
        "test_sessions": test_sessions,
        "session_overlap": session_label_overlap,
        "subject_session_overlap": subject_session_overlap,
    }


def write_authentication_report(
    report_path,
    metrics_df,
    thresholds_df,
    trials_df,
    limitation,
    output_paths,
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

        lines.append(f"- Best model by EER: {best['model']}")
        lines.append(f"- Approximate EER: {best['EER']}")
        lines.append(f"- EER threshold: {best['EER_threshold']}")
        lines.append(f"- FAR at EER: {best['FAR_at_EER']}")
        lines.append(f"- FRR at EER: {best['FRR_at_EER']}")
        lines.append(f"- AUC: {best['AUC']}")
        lines.append(f"- Genuine trials per model: {int(best['genuine_trials'])}")
        lines.append(f"- Impostor trials per model: {int(best['impostor_trials'])}")

    lines.append("")

    lines.append("## Authentication setup")
    lines.append("")
    lines.append(
        "This evaluation converts the subject-identification pipeline into an authentication-style verification task. "
        "For each test segment, the true subject creates a genuine trial, and other enrolled subjects create impostor trials. "
        "The model score is the probability assigned to the claimed subject."
    )
    lines.append("")
    lines.append("Decision rule:")
    lines.append("")
    lines.append("```text")
    lines.append("if score >= threshold: accept")
    lines.append("if score < threshold: reject")
    lines.append("```")
    lines.append("")

    lines.append("## Model metrics")
    lines.append("")
    if not metrics_df.empty:
        lines.append(metrics_df.to_markdown(index=False))
    else:
        lines.append("No model metrics available.")
    lines.append("")

    lines.append("## Limitation level")
    lines.append("")
    lines.append(f"- Limitation level: `{limitation['limitation_level']}`")
    lines.append(f"- Reason: {limitation['reason']}")
    lines.append(f"- Allowed claim: {limitation['allowed_claim']}")
    lines.append(f"- Not allowed claim: {limitation['not_allowed_claim']}")
    lines.append(f"- Train sessions: {limitation['train_sessions']}")
    lines.append(f"- Test sessions: {limitation['test_sessions']}")
    lines.append(f"- Shared session labels: {limitation['session_overlap']}")
    lines.append(f"- Subject-session overlap: {limitation.get('subject_session_overlap', [])}")
    lines.append(f"- Missing test subjects: {limitation['missing_test_subjects']}")
    lines.append(f"- Missing train subjects: {limitation['missing_train_subjects']}")
    lines.append("")

    lines.append("## Output files")
    lines.append("")
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{relative_path(path)}`")
    lines.append("")

    lines.append("## Important interpretation")
    lines.append("")
    lines.append(
        "This is an authentication-style baseline because it generates genuine and impostor trials and reports FAR, FRR, EER, and AUC. "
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
    lines.append(f"- Train rows: {limitation['train_rows']}")
    lines.append(f"- Test rows: {limitation['test_rows']}")
    lines.append(f"- Train subject count: {limitation['train_subject_count']}")
    lines.append(f"- Test subject count: {limitation['test_subject_count']}")
    lines.append(f"- Missing test subjects: {limitation['missing_test_subjects']}")
    lines.append(f"- Missing train subjects: {limitation['missing_train_subjects']}")
    lines.append(f"- Train sessions: {limitation['train_sessions']}")
    lines.append(f"- Test sessions: {limitation['test_sessions']}")
    lines.append(f"- Shared session labels: {limitation['session_overlap']}")
    lines.append(f"- Subject-session overlap: {limitation.get('subject_session_overlap', [])}")
    lines.append("")
    lines.append("## Test coverage note")
    lines.append("")
    if limitation["missing_test_subjects"]:
        lines.append("At least one enrolled subject has no held-out test segment, so authentication metrics do not evaluate every enrolled subject.")
    else:
        lines.append("Every enrolled subject appears in the held-out test set.")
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
    lines.append("- Use train/test splits with disjoint subject-session pairs.")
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

    feature_columns = get_feature_columns(train_df, test_df)

    if not feature_columns:
        raise ValueError("No usable numeric feature columns found for authentication evaluation.")

    X_train, X_test, y_train, y_test, train_clean, test_clean = prepare_xy(
        train_df,
        test_df,
        feature_columns,
    )

    if y_train.nunique() < 2:
        raise ValueError("Authentication evaluation requires at least 2 enrolled subjects.")

    missing_test_classes = sorted(set(y_test.astype(str)) - set(y_train.astype(str)))

    if missing_test_classes:
        raise ValueError(f"Test set contains subjects not present in train/enrollment set: {missing_test_classes}")

    models = make_models()
    models = filter_models(models, selected_model_names=selected_model_names)

    all_trials = []
    model_status_rows = []

    for model_name, model in models.items():
        try:
            model.fit(X_train, y_train)

            trials_df = build_authentication_trials(
                model_name=model_name,
                model=model,
                X_test=X_test,
                test_clean=test_clean,
                y_test=y_test,
                max_impostors_per_segment=max_impostors_per_segment,
            )

            all_trials.append(trials_df)

            model_status_rows.append(
                {
                    "model": model_name,
                    "status": "ok",
                    "message": "",
                    "trial_count": int(len(trials_df)),
                }
            )

        except Exception as error:
            model_status_rows.append(
                {
                    "model": model_name,
                    "status": "failed",
                    "message": str(error),
                    "trial_count": 0,
                }
            )

    if not all_trials:
        raise ValueError("No authentication trials were generated.")

    trials_df = pd.concat(all_trials, ignore_index=True)

    thresholds_df = calculate_threshold_metrics(
        trials_df,
        threshold_step=threshold_step,
    )

    metrics_df = calculate_model_metrics(
        trials_df,
        thresholds_df,
    )

    model_status_df = pd.DataFrame(model_status_rows)

    limitation = analyze_limitations(train_clean, test_clean)

    trials_path = output_dir / "authentication_trials.csv"
    thresholds_path = output_dir / "authentication_thresholds.csv"
    metrics_path = output_dir / "authentication_metrics.csv"
    model_status_path = output_dir / "authentication_model_status.csv"
    report_path = output_dir / "authentication_report.md"
    limitation_report_path = output_dir / "authentication_limitation_report.md"

    trials_df.to_csv(trials_path, index=False)
    thresholds_df.to_csv(thresholds_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    model_status_df.to_csv(model_status_path, index=False)

    output_paths = {
        "authentication trials": trials_path,
        "threshold sweep": thresholds_path,
        "authentication metrics": metrics_path,
        "model status": model_status_path,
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
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "subject_count": int(y_train.nunique()),
        "tested_subject_count": limitation["test_subject_count"],
        "missing_test_subjects": limitation["missing_test_subjects"],
        "model_count": int(len(models)),
        "successful_model_count": int((model_status_df["status"] == "ok").sum()),
        "trial_count": int(len(trials_df)),
        "limitation_level": limitation["limitation_level"],
        "best_model": best.get("model"),
        "best_EER": clean_float(best.get("EER")),
        "best_EER_threshold": clean_float(best.get("EER_threshold")),
        "best_AUC": clean_float(best.get("AUC")),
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
