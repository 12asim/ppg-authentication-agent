import json

try:
    from real_ppg.common.tool_result import ToolResult
    from real_ppg.ui.console import console
except ModuleNotFoundError:
    from common.tool_result import ToolResult
    from ui.console import console


def _print_tool_result(result, verbose=False):
    if isinstance(result, ToolResult):
        console.real_ppg_verbose = verbose
        console.print(result)
        return True

    return False


def choose_plan_manual_fallback(available_tools):
    tool_names = list(available_tools.keys())

    print()
    print("LLM planning failed. Choose tools manually:")
    print()

    for index, tool_name in enumerate(tool_names, start=1):
        description = available_tools[tool_name]["description"]
        print(f"{index}. {tool_name} - {description}")

    print()
    print("Enter one number or multiple numbers separated by commas.")
    print("Example: 2,3,4")
    print()

    while True:
        choice = input("Enter tool number(s), or 'cancel': ").strip()

        if choice.lower() in {"cancel", "quit", "exit"}:
            return [], "User cancelled manual fallback."

        parts = [part.strip() for part in choice.split(",") if part.strip()]

        if not parts:
            print("Invalid choice. Try again.")
            continue

        if all(part.isdigit() for part in parts):
            indexes = [int(part) for part in parts]

            if all(1 <= index <= len(tool_names) for index in indexes):
                plan = []

                for index in indexes:
                    tool_name = tool_names[index - 1]
                    plan.append(
                        {
                            "tool_name": tool_name,
                            "reason": "Manual fallback selection.",
                        }
                    )

                return plan, "Manual fallback workflow selection."

        print("Invalid choice. Try again.")


def print_result_verbose(result):
    if _print_tool_result(result, verbose=True):
        return

    if isinstance(result, dict):
        print(json.dumps(result, indent=2, default=str))
    else:
        print(result)


def print_result_normal(tool_name, result):
    if _print_tool_result(result):
        return

    if not isinstance(result, dict):
        print(f"OK: {tool_name} completed.")
        return

    if result.get("success") is False:
        print(f"FAILED: {tool_name}")

        if result.get("message"):
            print(result["message"])

        if result.get("stderr"):
            print(result["stderr"].strip().splitlines()[-1])

        return

    print(f"OK: {result.get('message', tool_name + ' completed.')}")

    important_keys = [
        ("report_path", "Report"),
        ("manifest_path", "Manifest"),
        ("output_data_dir", "Standardized data"),
        ("standardized_data_dir", "Standardized data"),
        ("preprocessing_output_dir", "Preprocessing output"),
        ("pipeline_output_root", "Pipeline output"),
        ("compatibility", "Compatibility"),
        ("possible_ppg_file_count", "Possible PPG files"),
        ("subject_count", "Subjects"),
        ("sampling_rate_hz_mean", "Sampling rate"),
        ("segment_count", "Segments"),
        ("good_segment_count", "Good segments"),
        ("feature_row_count", "Feature rows"),
        ("best_model", "Best model"),
        ("best_accuracy", "Best accuracy"),
        ("standardized_file_count", "Standardized files"),
        ("failed_file_count", "Failed files"),
        ("recommendation", "Recommendation"),
        ("recommended_next_step", "Recommended next step"),
    ]

    for key, label in important_keys:
        value = result.get(key)

        if value is None:
            continue

        if key == "sampling_rate_hz_mean" and isinstance(value, (int, float)):
            print(f"{label}: {value:.3f} Hz")
        else:
            print(f"{label}: {value}")

    if tool_name == "get_pipeline_status":
        completed = result.get("completed_steps", [])
        missing = result.get("missing_steps", [])

        print(f"Completed steps: {len(completed)}")
        print(f"Missing steps: {len(missing)}")

        if missing:
            print(f"Next missing: {missing[0]}")

    if tool_name == "list_expected_outputs":
        outputs = result.get("outputs", {})
        existing = [name for name, info in outputs.items() if info.get("exists")]
        missing = [name for name, info in outputs.items() if not info.get("exists")]

        print(f"Existing outputs: {len(existing)}")
        print(f"Missing outputs: {len(missing)}")

        if missing:
            print(f"Next missing output: {missing[0]}")


def run_workflow_plan(
    plan,
    available_tools,
    verbose=False,
    planner_used=None,
    overall_reason=None,
):
    if not plan:
        print("No tools selected.")
        return

    print("Plan:")

    for index, step in enumerate(plan, start=1):
        tool_name = step["tool_name"]

        if verbose and step.get("reason"):
            print(f"{index}. {tool_name} — {step['reason']}")
        else:
            print(f"{index}. {tool_name}")

    if verbose:
        if planner_used:
            print(f"Planner: {planner_used}")

        if overall_reason:
            print(f"Reason: {overall_reason}")

    print()
    print("Running...")

    total_steps = len(plan)
    summary = []

    for index, step in enumerate(plan, start=1):
        tool_name = step["tool_name"]
        tool_function = available_tools[tool_name]["function"]

        if verbose:
            print()
            print("=" * 60)
            print(f"Step {index}/{total_steps}: {tool_name}")

            if step.get("reason"):
                print("Reason:", step["reason"])

            print("=" * 60)

        try:
            result = tool_function()
        except Exception as error:
            print(f"FAILED: {tool_name}")
            print(str(error))

            summary.append(
                {
                    "tool_name": tool_name,
                    "success": False,
                    "message": str(error),
                }
            )

            break

        success = True

        if isinstance(result, dict) and result.get("success") is False:
            success = False
        elif isinstance(result, ToolResult) and result.success is False:
            success = False

        if verbose:
            print_result_verbose(result)
        else:
            print_result_normal(tool_name, result)

        summary.append(
            {
                "tool_name": tool_name,
                "success": success,
                "message": result.get("message", "") if isinstance(result, dict) else result.summary if isinstance(result, ToolResult) else "",
            }
        )

        if not success:
            break

        if not verbose and index != total_steps:
            print()

    if verbose:
        print()
        print("=" * 60)
        print("Workflow summary")
        print("=" * 60)

        for item in summary:
            status = "OK" if item["success"] else "FAILED"
            print(f"- {item['tool_name']}: {status}")

            if item.get("message"):
                print(f"  {item['message']}")

        print()


def print_tool_result(tool_name, result, verbose=False):
    if _print_tool_result(result, verbose=verbose):
        return

    if verbose:
        print(result)
        return

    if isinstance(result, dict):
        success = result.get("success")
        message = result.get("message")

        if success is False:
            print(f"ERROR: {message or tool_name + ' failed.'}")
            return

        print(f"OK: {message or tool_name + ' completed.'}")

        for key in [
            "report",
            "report_path",
            "best_model",
            "train_accuracy",
            "test_accuracy",
            "validation_accuracy",
        ]:
            if key in result:
                label = key.replace("_", " ").title()
                print(f"{label}: {result[key]}")
        return

    print(result)
