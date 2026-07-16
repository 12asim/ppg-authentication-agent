from pathlib import Path

try:
    from real_ppg import config
    from real_ppg import dataset_manager
    from real_ppg.common.tool_result import ToolResult
    from real_ppg.tools.tools_common import (
        get_active_dataset_dir,
        get_active_run_dir,
        make_tool_result,
        selected_artifacts,
        selected_values,
    )
except ModuleNotFoundError:
    import config
    import dataset_manager
    from common.tool_result import ToolResult
    from tools_common import (
        get_active_dataset_dir,
        get_active_run_dir,
        make_tool_result,
        selected_artifacts,
        selected_values,
    )


def _inspect_active_dataset_raw():
    try:
        from real_ppg.reports import dataset_intake
    except ModuleNotFoundError:
        import dataset_intake

    return dataset_intake.inspect_dataset_folder(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
    )


def _is_recommendation_key(key):
    return "recommend" in str(key).lower()


def _dataset_display_name(dataset_dir):
    if not dataset_dir:
        return None

    dataset_path = Path(str(dataset_dir))

    for dataset_name, configured_path in dataset_manager.DATASETS.items():
        if str(dataset_path) == str(Path(configured_path)):
            return dataset_name

    return dataset_path.parent.name if dataset_path.name == config.DATA_DIR_NAME else dataset_path.name


def _status_label(compatibility):
    if compatibility == "yes":
        return "Compatible"

    if compatibility == "partial":
        return "Partially compatible"

    if compatibility == "no":
        return "Not compatible"

    return compatibility


def _with_unit(value, unit):
    if value is None:
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return value

    return f"{number:.2f} {unit}"


def _filenames(values):
    return [Path(str(value)).name for value in values or []]


def _clean_sentences(values):
    return [str(value).rstrip(".") for value in values or []]


def _tool_result_from_inspection(result):
    metrics = {
        "Dataset": _dataset_display_name(result.get("dataset_dir")),
        "Status": _status_label(result.get("compatibility")),
        "Files": result.get("total_files"),
        "PPG Files": result.get("possible_ppg_file_count"),
        "Subjects": result.get("subject_count"),
        "Sampling Rate": _with_unit(result.get("sampling_rate_hz_mean"), "Hz"),
        "Avg Duration": _with_unit(result.get("duration_seconds_mean"), "sec"),
        "File Types": result.get("file_type_counts"),
        "First Files": _filenames(result.get("first_files")),
        "Compatibility": _clean_sentences(result.get("compatibility_reasons")),
    }
    artifacts = {}
    recommendations = []
    warnings = []

    for key, value in result.items():
        if _is_recommendation_key(key):
            if value:
                if isinstance(value, list):
                    recommendations.extend(str(item) for item in value)
                else:
                    recommendations.append(str(value))

    if not result.get("success") and result.get("message"):
        warnings.append(str(result["message"]))

    summary = (
        f"Inspection completed for {result.get('dataset_dir')}."
        if result.get("success")
        else f"Inspection failed for {result.get('dataset_dir')}."
    )

    return ToolResult(
        success=bool(result.get("success")),
        title="Active Dataset Inspection",
        summary=summary,
        metrics=metrics,
        artifacts=artifacts,
        warnings=warnings,
        recommendations=recommendations,
        raw=result,
    )


def inspect_active_dataset():
    return _tool_result_from_inspection(_inspect_active_dataset_raw())


def check_active_dataset_compatibility():
    result = _inspect_active_dataset_raw()

    if not result.get("success"):
        return make_tool_result(
            result,
            title="Active Dataset Compatibility",
            metrics={"Dataset": _dataset_display_name(result.get("dataset_dir"))},
            warnings=[result.get("message")],
        )

    compatibility = result.get("compatibility")
    compatible = compatibility == "yes"

    raw = {
        "success": True,
        "compatible": compatible,
        "dataset_dir": result.get("dataset_dir"),
        "compatibility": compatibility,
        "compatibility_reasons": result.get("compatibility_reasons"),
        "recommended_next_step": result.get("recommended_next_step"),
        "total_files": result.get("total_files"),
        "supported_files": result.get("supported_files"),
        "possible_ppg_file_count": result.get("possible_ppg_file_count"),
        "subject_count": result.get("subject_count"),
        "subject_ids_preview": result.get("subject_ids_preview"),
        "session_ids": result.get("session_ids"),
        "sampling_rate_hz_mean": result.get("sampling_rate_hz_mean"),
        "duration_seconds_mean": result.get("duration_seconds_mean"),
    }

    return make_tool_result(
        raw,
        title="Active Dataset Compatibility",
        metrics={
            "Dataset": _dataset_display_name(raw.get("dataset_dir")),
            "Status": _status_label(raw.get("compatibility")),
            "Compatible": raw.get("compatible"),
            "Files": raw.get("total_files"),
            "PPG Files": raw.get("possible_ppg_file_count"),
            "Subjects": raw.get("subject_count"),
            "Sampling Rate": _with_unit(raw.get("sampling_rate_hz_mean"), "Hz"),
            "Avg Duration": _with_unit(raw.get("duration_seconds_mean"), "sec"),
            "Compatibility": _clean_sentences(raw.get("compatibility_reasons")),
        },
        recommendations=[raw.get("recommended_next_step")],
    )


def generate_active_dataset_intake_report():
    try:
        from real_ppg.reports import dataset_intake
    except ModuleNotFoundError:
        import dataset_intake

    active_run_dir = get_active_run_dir()
    active_run_dir.mkdir(parents=True, exist_ok=True)

    result = dataset_intake.generate_dataset_intake_report(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
        output_path=active_run_dir / config.INTAKE_REPORT_FILENAME,
    )

    return make_tool_result(
        result,
        title="Active Dataset Intake Report",
        metrics={
            "Dataset": _dataset_display_name(result.get("dataset_dir")),
            "Status": _status_label(result.get("compatibility")),
            "Files": result.get("total_files"),
            "PPG Files": result.get("possible_ppg_file_count"),
            "Subjects": result.get("subject_count"),
            "Sampling Rate": _with_unit(result.get("sampling_rate_hz_mean"), "Hz"),
            "Avg Duration": _with_unit(result.get("duration_seconds_mean"), "sec"),
            "File Types": result.get("file_type_counts"),
        },
        artifacts=selected_artifacts(result, [("report_path", "Report")]),
        recommendations=[result.get("recommended_next_step")],
    )


def generate_active_dataset_manifest():
    try:
        from real_ppg.reports import dataset_intake
    except ModuleNotFoundError:
        import dataset_intake

    active_run_dir = get_active_run_dir()
    active_run_dir.mkdir(parents=True, exist_ok=True)

    result = dataset_intake.generate_dataset_manifest(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
        output_path=active_run_dir / config.MANIFEST_FILENAME,
    )

    return make_tool_result(
        result,
        title="Active Dataset Manifest",
        metrics={
            "Dataset": _dataset_display_name(result.get("dataset_dir")),
            "Status": _status_label(result.get("compatibility")),
            "Rows": result.get("manifest_row_count"),
            "PPG Files": result.get("possible_ppg_file_count"),
            "Subjects": result.get("subject_count"),
            "Sessions": result.get("session_ids"),
            "Sampling Rate": _with_unit(result.get("sampling_rate_hz_mean"), "Hz"),
            "Avg Duration": _with_unit(result.get("duration_seconds_mean"), "sec"),
        },
        artifacts=selected_artifacts(result, [("manifest_path", "Manifest")]),
        recommendations=[result.get("recommended_next_step")],
    )


def standardize_active_dataset():
    try:
        from real_ppg.reports import dataset_intake
        from real_ppg.pipeline import dataset_standardizer
    except ModuleNotFoundError:
        import dataset_intake
        import dataset_standardizer

    active_run_dir = get_active_run_dir()
    active_run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = active_run_dir / config.MANIFEST_FILENAME

    manifest_result = dataset_intake.generate_dataset_manifest(
        dataset_dir=get_active_dataset_dir(),
        max_files=1000000,
        output_path=manifest_path,
    )

    if not manifest_result.get("success"):
        return manifest_result

    result = dataset_standardizer.standardize_dataset_from_manifest(
        manifest_path=manifest_path,
        output_dir=active_run_dir / config.STANDARDIZED_DIR_NAME,
    )

    return make_tool_result(
        result,
        title="Active Dataset Standardization",
        metrics=selected_values(
            result,
            [
                ("standardized_file_count", "Standardized Files"),
                ("failed_file_count", "Failed Files"),
                ("subject_count", "Subjects"),
                ("session_ids", "Sessions"),
                ("format", "Format"),
                ("failed_preview", "Failed Files Preview"),
            ],
        ),
        artifacts=selected_artifacts(
            result,
            [
                ("source_manifest", "Source Manifest"),
                ("output_dir", "Output"),
                ("output_data_dir", "Data"),
                ("summary_path", "Summary"),
                ("dataset_info_path", "Dataset Info"),
            ],
        ),
    )


def set_active_dataset(dataset_name):
    normalized_name = dataset_manager.normalize_dataset_name(dataset_name)

    if dataset_manager.get_dataset_path(normalized_name) is None:
        return {
            "success": False,
            "message": f"Unknown dataset '{dataset_name}'. Available datasets: {config.DATASET_ARFINA}, {config.DATASET_SEEING_RED}.",
            "available_datasets": sorted(dataset_manager.DATASETS.keys()),
        }

    result = dataset_manager.set_active_dataset(normalized_name)

    return {
        "success": True,
        "message": f"Active dataset set to {normalized_name}: {result['path']}",
        "dataset_name": normalized_name,
        "active_dataset_dir": result["path"],
    }


def use_arfina_dataset():
    return set_active_dataset(config.DATASET_ARFINA)


def use_seeing_red_dataset():
    return set_active_dataset(config.DATASET_SEEING_RED)
