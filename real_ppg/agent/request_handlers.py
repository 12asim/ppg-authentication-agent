try:
    from real_ppg import dataset_manager
except ModuleNotFoundError:
    import dataset_manager

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config

try:
    from real_ppg.agent.report_commands import REPORT_COMMANDS
except ModuleNotFoundError:
    from report_commands import REPORT_COMMANDS

try:
    from real_ppg.agent.summary_commands import SUMMARY_COMMANDS
except ModuleNotFoundError:
    from summary_commands import SUMMARY_COMMANDS


def _print_dataset_switch(dataset_name):
    result = dataset_manager.set_active_dataset(dataset_name)
    print(f"OK: Active dataset set to {result['dataset']}")
    print(f"{config.ACTIVE_DATASET_ENV}={result['path']}")
    return result


def handle_dataset_switch(
    normalized_request,
    tools_module=None,
    available_tools=None,
    print_tool_result=None,
    verbose=False,
    dataset_name=None,
):
    dataset_switch_commands = {
        config.DATASET_ARFINA: config.DATASET_ARFINA,
        "use-arfina": config.DATASET_ARFINA,
        "seeing-red": config.DATASET_SEEING_RED,
        "use-seeing-red": config.DATASET_SEEING_RED,
    }

    dataset_switch_target = dataset_name

    if dataset_switch_target is None:
        dataset_switch_target = dataset_switch_commands.get(normalized_request)

        request_words = set(normalized_request.replace("-", " ").split())
        asks_to_change_dataset = bool(
            {"dataset", "data", "use", "switch", "change", "set"} & request_words
        )

        if dataset_switch_target is None and asks_to_change_dataset:
            if config.DATASET_ARFINA in request_words:
                dataset_switch_target = config.DATASET_ARFINA
            elif "seeing" in request_words and "red" in request_words:
                dataset_switch_target = config.DATASET_SEEING_RED

    if dataset_switch_target is None:
        return False

    _print_dataset_switch(dataset_switch_target)

    if dataset_name is not None:
        return True

    wants_full_project_workflow = any(
        phrase in normalized_request
        for phrase in [
            "finish whatever is missing",
            "whatever is missing",
            "anything missing",
            "complete anything",
            "complete the pipeline",
            "finish the pipeline",
            "finish workflow",
            "full workflow",
            "missing workflow",
            "complete every missing",
            "every missing workflow",
            "starting from zero",
            "from zero",
            "do everything",
            "run everything",
            "summarize",
            "summary",
            "best model",
            "train accuracy",
            "test accuracy",
            "validation accuracy",
            "limitations",
        ]
    )

    if wants_full_project_workflow:
        print("\nChecking pipeline status...")
        status_result = tools_module.get_pipeline_status()
        missing_steps = status_result.get("missing_steps", [])

        missing_step_to_tool = {
            "active dataset intake report": "generate_active_dataset_intake_report",
            "active dataset manifest": "generate_active_dataset_manifest",
            "standardization": "standardize_active_dataset",
            "preprocessing": "preprocess_standardized_active_dataset",
            "full active pipeline": "run_standardized_active_full_pipeline",
            "60/20/20 split": "create_active_three_way_split",
            "training pipeline": "run_active_train_pipeline",
            "validation pipeline": "run_active_validation_pipeline",
            "vital signs by segment": "extract_active_vital_signs",
            "vital signs summary by subject": "extract_active_vital_signs",
            "vital signs report": "extract_active_vital_signs",
            "authentication trials": "evaluate_active_authentication",
            "authentication thresholds": "evaluate_active_authentication",
            "authentication metrics": "evaluate_active_authentication",
            "authentication report": "evaluate_active_authentication",
            "authentication limitation report": "evaluate_active_authentication",
            "active experiment report": "generate_active_experiment_report",
            "evaluation protocol check": "check_evaluation_protocol",
        }

        workflow_steps = []
        seen_tools = set()

        for missing_step in missing_steps:
            tool_name = missing_step_to_tool.get(missing_step)
            if tool_name and tool_name not in seen_tools:
                workflow_steps.append(tool_name)
                seen_tools.add(tool_name)

        print(f"Missing steps: {len(missing_steps)}")
        if workflow_steps:
            print("Planned tools:")
            for planned_tool in workflow_steps:
                print(f"- {planned_tool}")
        else:
            print("No missing workflow outputs detected.")

        for tool_name in workflow_steps:
            print(f"\nRunning {tool_name}...")
            result = available_tools[tool_name]["function"]()
            print_tool_result(tool_name, result, verbose=verbose)

            if isinstance(result, dict) and result.get("success") is False:
                print("Stopping workflow because this step failed.")
                break

    return True


def handle_summary_request(normalized_request):
    summary_target = SUMMARY_COMMANDS.get(normalized_request)

    summary_words = set(normalized_request.replace("-", " ").split())
    asks_to_show_summary = bool(
        {"show", "display", "print", "summary", "summarize", "result", "results"} & summary_words
    )

    if summary_target is None and asks_to_show_summary:
        if "arfina" in summary_words:
            summary_target = SUMMARY_COMMANDS["show-arfina-summary"]
        elif "seeing" in summary_words and "red" in summary_words:
            summary_target = SUMMARY_COMMANDS["show-seeing-red-summary"]

    if summary_target is None:
        return False

    print(f"\n{summary_target['title']}")
    print("-" * len(summary_target["title"]))
    print(f"Subjects: {summary_target['subjects']}")
    print(f"Feature rows: {summary_target['rows']}")
    print(
        "Split: "
        f"{summary_target['train_rows']} train, "
        f"{summary_target['test_rows']} test, "
        f"{summary_target['validation_rows']} validation"
    )
    print(f"Best model: {summary_target['best_model']}")
    print(f"Test accuracy: {summary_target['test_accuracy']:.5f}")
    print(f"Validation accuracy: {summary_target['validation_accuracy']:.5f}")

    if "mean_hr_bpm" in summary_target:
        print("Vital signs:")
        print(f"  Good segments: {summary_target['vital_good_segments']}")
        print(f"  Warning segments: {summary_target['vital_warning_segments']}")
        print(f"  Failed segments: {summary_target['vital_failed_segments']}")
        print(f"  Mean HR: {summary_target['mean_hr_bpm']:.2f} bpm")
        print(f"  Median HR: {summary_target['median_hr_bpm']:.2f} bpm")

    print(f"Note: {summary_target['note']}")
    return True


def handle_report_request(normalized_request):
    report_target = REPORT_COMMANDS.get(normalized_request)

    report_words = set(normalized_request.replace("-", " ").split())
    asks_to_show_report = bool(
        {"show", "display", "open", "print", "report", "reports", "result", "results", "summary"} & report_words
    )

    if report_target is None and asks_to_show_report:
        if "arfina" in report_words:
            report_target = REPORT_COMMANDS["show-arfina-report"]
        elif "seeing" in report_words and "red" in report_words:
            report_target = REPORT_COMMANDS["show-seeing-red-report"]

    if report_target is None:
        return False

    for report_path in report_target:
        print("\n" + "=" * 80)
        print(report_path)
        print("=" * 80)

        if not report_path.exists():
            print(f"Missing report: {report_path}")
            continue

        report_text = report_path.read_text(errors="replace")
        lines = report_text.splitlines()

        for line in lines[:80]:
            print(line)

        if len(lines) > 80:
            print(f"... truncated, showing first 80 of {len(lines)} lines ...")

    return True
