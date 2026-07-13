from pathlib import Path
import argparse
import json
import os
import re
import urllib.request
import urllib.error
from datetime import datetime

try:
    from google import genai
except ImportError:
    genai = None

try:
    from real_ppg import tools
except ModuleNotFoundError:
    import tools


PROJECT_ROOT = Path(__file__).resolve().parent.parent


try:
    from real_ppg.langchain_intent_router import route_request as route_langchain_intent
except Exception:
    route_langchain_intent = None

AVAILABLE_TOOLS = {
    "inspect_active_dataset": {
        "function": tools.inspect_active_dataset,
        "description": "Inspect the active dataset folder from ACTIVE_DATASET_DIR and summarize files, formats, possible PPG files, subjects, sessions, and sampling rate.",
    },
    "check_active_dataset_compatibility": {
        "function": tools.check_active_dataset_compatibility,
        "description": "Check whether the active dataset looks compatible with the current PPG pipeline and recommend the next step.",
    },
    "generate_active_dataset_intake_report": {
        "function": tools.generate_active_dataset_intake_report,
        "description": "Generate and save a Markdown intake report for the active dataset folder.",
    },
    "generate_active_dataset_manifest": {
        "function": tools.generate_active_dataset_manifest,
        "description": "Generate a structured manifest CSV for the active dataset, listing compatible PPG files, subject IDs, session IDs, columns, sampling rate, duration, and row counts.",
    },
    "standardize_active_dataset": {
        "function": tools.standardize_active_dataset,
        "description": "Generate a manifest for the active dataset and standardize compatible PPG files into clean time/ppg CSV files.",
    },
    "preprocess_standardized_active_dataset": {
        "function": tools.preprocess_standardized_active_dataset,
        "description": "Standardize the active dataset and run preprocessing on the standardized time/ppg CSV files.",
    },
    "run_standardized_active_full_pipeline": {
        "function": tools.run_standardized_active_full_pipeline,
        "description": "Run the active dataset through intake, manifest generation, standardization, preprocessing, segmentation, quality check, feature extraction, and baseline model training.",
    },
    "extract_active_vital_signs": {
        "function": tools.extract_active_vital_signs,
        "description": "Extract PPG-derived vital signs, heart-rate estimates, pulse-interval features, quality flags, and vital-sign reports from the active pipeline outputs.",
    },
    "evaluate_active_authentication": {
        "function": tools.evaluate_active_authentication,
        "description": "Run authentication-style PPG verification using genuine and impostor trials, then report FAR, FRR, EER, AUC, and dataset limitations.",
    },
    "create_active_three_way_split": {
        "function": tools.create_active_three_way_split,
        "description": "Create a 60/20/20 train/test/validation split for the active PPG pipeline outputs.",
    },
    "run_active_train_pipeline": {
        "function": tools.run_active_train_pipeline,
        "description": "Train multiple models on the 60% train split and compare them on the 20% test split.",
    },
    "run_active_validation_pipeline": {
        "function": tools.run_active_validation_pipeline,
        "description": "Evaluate the saved best model on the untouched final 20% validation split without retraining.",
    },
    "generate_active_experiment_report": {
        "function": tools.generate_active_experiment_report,
        "description": "Generate one Markdown report summarizing the active dataset experiment, including preprocessing, segmentation, quality, features, model comparison, best model, accuracy, and limitations.",
    },
    "check_evaluation_protocol": {
        "function": tools.check_evaluation_protocol,
        "description": "Check whether the current evaluation protocol is trustworthy or only a sanity check.",
    },
    "list_expected_outputs": {
        "function": tools.list_expected_outputs,
        "description": "List expected output files and show whether each one exists.",
    },
    "get_pipeline_status": {
        "function": tools.get_pipeline_status,
        "description": "Check which pipeline steps are complete, which outputs exist, and what is missing.",
    },
    "recommend_next_step": {
        "function": tools.recommend_next_step,
        "description": "Recommend the next useful ML pipeline step based on current pipeline status.",
    },
}


EXIT_PHRASES = {"quit", "exit", "q"}



def load_env_file():
    env_path = PROJECT_ROOT / ".env"

    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        os.environ.setdefault(key, value)


def get_llm_provider():
    load_env_file()
    return os.getenv("LLM_PROVIDER", "ollama").strip().lower()


def get_planning_mode():
    """Return the planning mode. Normal project mode is AI-first planning."""
    load_env_file()
    return os.getenv("PLANNING_MODE", "ai").strip().lower()


def build_runtime_context():
    """
    Build lightweight context for the LLM planner.

    This helps Gemini plan from project state instead of only matching words.
    """
    context = {}

    try:
        context["pipeline_status"] = tools.get_pipeline_status()
    except Exception as error:
        context["pipeline_status_error"] = str(error)

    try:
        context["active_dataset"] = tools.check_active_dataset_compatibility()
    except Exception as error:
        context["active_dataset_error"] = str(error)

    try:
        context["expected_outputs"] = tools.list_expected_outputs()
    except Exception as error:
        context["expected_outputs_error"] = str(error)

    text = json.dumps(context, indent=2)

    if len(text) > 6000:
        text = text[:6000] + "\n... runtime context truncated ..."

    return text


def log_agent_decision(user_request, planner_used, overall_reason, plan):
    """
    Save the LLM plan for research traceability.
    """
    log_dir = PROJECT_ROOT / "outputs_private" / "agent_decisions"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"decision_{timestamp}.json"

    payload = {
        "timestamp": timestamp,
        "user_request": user_request,
        "planner_used": planner_used,
        "planning_mode": get_planning_mode(),
        "overall_reason": overall_reason,
        "plan": plan,
    }

    log_path.write_text(json.dumps(payload, indent=2))

    return log_path


def get_gemini_api_key():
    load_env_file()

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Missing Gemini API key. Add GEMINI_API_KEY=your_key_here to .env"
        )

    return api_key


def build_workflow_prompt(user_request):
    runtime_context = build_runtime_context()
    tool_lines = []

    for tool_name, tool_info in AVAILABLE_TOOLS.items():
        tool_lines.append(f"- {tool_name}: {tool_info['description']}")

    tool_list = "\n".join(tool_lines)

    return f"""
You are an AI workflow planner for a PPG research machine-learning agent.

You decide which tool or tools should run next. Python will only execute the tools you select.

Available tools:
{tool_list}

Current runtime context:
{runtime_context}

Planning rules:
- Return only valid JSON.
- Use the user's goal, available tools, and runtime context to choose the plan.
- Do not use keyword matching.
- Do not invent tool names.
- Use only tool names from the available tools list.
- Return an empty plan if the request is unrelated to the PPG pipeline.
- Choose one tool for a simple request.
- Choose multiple tools only when the user's goal clearly requires a sequence.
- Prefer active-dataset tools for dataset intake, standardization, full pipeline execution, and reports.

User request:
{user_request}

Return JSON in this format:
{{
  "plan": [
    {{"tool_name": "TOOL_NAME", "reason": "short reason"}}
  ],
  "overall_reason": "short reason for the full plan"
}}
""".strip()


def extract_json(text):
    text = text.strip()
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError(f"Could not find JSON in response: {text}")

    return json.loads(match.group(0))


def normalize_plan(parsed):
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be a dictionary.")

    raw_plan = parsed.get("plan")

    if raw_plan is None:
        single_tool = parsed.get("tool_name") or parsed.get("tool")
        if single_tool:
            raw_plan = [{"tool_name": single_tool, "reason": parsed.get("reason", "")}]
        else:
            raw_plan = []

    if not raw_plan and "tools" in parsed:
        raw_plan = parsed["tools"]

    if not isinstance(raw_plan, list):
        raise ValueError("Plan must be a list.")

    normalized = []

    for step in raw_plan:
        if isinstance(step, str):
            tool_name = step
            reason = ""
        elif isinstance(step, dict):
            tool_name = step.get("tool_name") or step.get("tool")
            reason = step.get("reason", "")
        else:
            raise ValueError(f"Invalid plan step: {step}")

        if not tool_name:
            raise ValueError(f"Plan step missing tool name: {step}")

        if tool_name not in AVAILABLE_TOOLS:
            raise ValueError(
                f"LLM selected invalid tool: {tool_name}. This tool will not run."
            )

        normalized.append(
            {
                "tool_name": tool_name,
                "reason": reason,
            }
        )

    return normalized, parsed.get("overall_reason", "")


def choose_plan_with_gemini(user_request):
    if genai is None:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install -U google-genai"
        )

    api_key = get_gemini_api_key()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

    client = genai.Client(api_key=api_key)
    prompt = build_workflow_prompt(user_request)

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )

    parsed = extract_json(response.text)
    plan, overall_reason = normalize_plan(parsed)

    return plan, overall_reason


def choose_plan_with_ollama(user_request):
    load_env_file()

    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
    model_name = os.getenv("OLLAMA_MODEL", "gemma3:1b")

    prompt = build_workflow_prompt(user_request)

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        ollama_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure the Ollama app is running."
        ) from error

    content = result.get("message", {}).get("content", "").strip()

    if not content:
        raise ValueError(f"Ollama returned empty content: {result}")

    parsed = extract_json(content)
    plan, overall_reason = normalize_plan(parsed)

    return plan, overall_reason


def choose_plan_with_llm(user_request):
    provider = get_llm_provider()

    if provider == "ollama":
        plan, overall_reason = choose_plan_with_ollama(user_request)
        return plan, overall_reason, "Ollama"

    if provider == "gemini":
        plan, overall_reason = choose_plan_with_gemini(user_request)
        return plan, overall_reason, "Gemini"

    raise RuntimeError(
        f"Unknown LLM_PROVIDER={provider}. Use 'ollama' or 'gemini'."
    )


def print_help():
    print()
    print("Ask naturally, for example:")
    print("- Inspect the active PPG dataset and tell me if it can run.")
    print("- Run the full active dataset workflow and generate a report.")
    print("- Check whether the current evaluation is trustworthy.")
    print()
    print("Direct backup commands:")
    print("- tools")
    print("- status")
    print("- inspect-active")
    print("- compat")
    print("- manifest")
    print("- standardize")
    print("- preprocess-active")
    print("- run-active")
    print("- experiment-report")
    print("- quit")
    print()

def print_tools():
    print()
    print("Direct commands:")
    print("  tools")
    print("  status")
    print("  quit")
    print()
    print("Workflow commands:")
    print("  1. inspect-active")
    print("  2. compat")
    print("  3. manifest")
    print("  4. standardize")
    print("  5. preprocess-active")
    print("  6. run-active")
    print("  7. vital-signs")
    print("  8. authentication")
    print("  9. experiment-report")
    print()
    print("AI prompts:")
    print("  inspect the active dataset")
    print("  run the full active pipeline")
    print("  what should I do next?")
    print()

def print_startup(verbose):
    provider = get_llm_provider()

    print("Real PPG Agent")
    print(f"Provider: {provider}")
    print(f"Planning: {get_planning_mode()}")

    if verbose:
        print("Mode: verbose")
    else:
        print("Mode: normal")

    print("Type a request, or type help / tools / status / quit.")
    print()


def choose_plan_manual_fallback():
    tool_names = list(AVAILABLE_TOOLS.keys())

    print()
    print("LLM planning failed. Choose tools manually:")
    print()

    for index, tool_name in enumerate(tool_names, start=1):
        description = AVAILABLE_TOOLS[tool_name]["description"]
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
    if isinstance(result, dict):
        print(json.dumps(result, indent=2, default=str))
    else:
        print(result)

def print_result_normal(tool_name, result):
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

def run_workflow_plan(plan, verbose=False, planner_used=None, overall_reason=None):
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
        tool_function = AVAILABLE_TOOLS[tool_name]["function"]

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

        if verbose:
            print_result_verbose(result)
        else:
            print_result_normal(tool_name, result)

        summary.append(
            {
                "tool_name": tool_name,
                "success": success,
                "message": result.get("message", "") if isinstance(result, dict) else "",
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


def handle_direct_command(command, verbose):
    command = command.lower().strip()

    if command == "help":
        print_help()
        return True

    if command == "tools":
        print_tools()
        return True

    direct_tool_commands = {
        "status": "get_pipeline_status",
        "outputs": "list_expected_outputs",
        "next": "recommend_next_step",
        "recommend": "recommend_next_step",

        "inspect-active": "inspect_active_dataset",
        "active": "inspect_active_dataset",

        "compat": "check_active_dataset_compatibility",
        "compatibility": "check_active_dataset_compatibility",
        "check-active": "check_active_dataset_compatibility",

        "intake-report": "generate_active_dataset_intake_report",
        "manifest": "generate_active_dataset_manifest",
        "standardize": "standardize_active_dataset",
        "preprocess-active": "preprocess_standardized_active_dataset",

        "run-active": "run_standardized_active_full_pipeline",
        "run-active-full": "run_standardized_active_full_pipeline",

        "vital-signs": "extract_active_vital_signs",

        "authentication": "evaluate_active_authentication",

        "three-way-split": "create_active_three_way_split",
        "split-60-20-20": "create_active_three_way_split",

        "train-pipeline": "run_active_train_pipeline",
        "validation-pipeline": "run_active_validation_pipeline",

        "experiment-report": "generate_active_experiment_report",
        "active-report": "generate_active_experiment_report",
    }

    if command in direct_tool_commands:
        tool_name = direct_tool_commands[command]

        run_workflow_plan(
            [{"tool_name": tool_name, "reason": "Direct command without LLM planning."}],
            verbose=verbose,
            planner_used="direct command",
            overall_reason="User selected a direct command.",
        )

        return True

    return False


def print_tool_result(tool_name, result, verbose=False):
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


def main():
    parser = argparse.ArgumentParser(description="Real PPG workflow agent.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed planning reasons, full tool output, stdout, and stderr.",
    )

    args = parser.parse_args()
    verbose = args.verbose

    print_startup(verbose=verbose)

    while True:
        user_request = input("> ").strip()

        if not user_request:
            continue

        normalized_request = user_request.lower().strip()
        normalized_request = "-".join(normalized_request.replace("_", " ").split())

        dataset_switch_commands = {
            "arfina": ("arfina", "data_private/arfina_processed/data"),
            "use-arfina": ("arfina", "data_private/arfina_processed/data"),
            "seeing-red": ("seeing_red", "data_private/seeing_red_agent_ready/data"),
            "use-seeing-red": ("seeing_red", "data_private/seeing_red_agent_ready/data"),
        }

        dataset_switch_target = dataset_switch_commands.get(normalized_request)

        request_words = set(normalized_request.replace("-", " ").split())
        asks_to_change_dataset = bool(
            {"dataset", "data", "use", "switch", "change", "set"} & request_words
        )

        if dataset_switch_target is None and asks_to_change_dataset:
            if "arfina" in request_words:
                dataset_switch_target = ("arfina", "data_private/arfina_processed/data")
            elif "seeing" in request_words and "red" in request_words:
                dataset_switch_target = ("seeing_red", "data_private/seeing_red_agent_ready/data")

        if dataset_switch_target is not None:
            dataset_name, dataset_path = dataset_switch_target
            os.environ["ACTIVE_DATASET_DIR"] = dataset_path

            env_path = Path(".env")
            env_lines = []
            if env_path.exists():
                env_lines = env_path.read_text().splitlines()

            updated_env_lines = []
            replaced_active_dataset = False

            for env_line in env_lines:
                if env_line.startswith("ACTIVE_DATASET_DIR="):
                    updated_env_lines.append(f"ACTIVE_DATASET_DIR={dataset_path}")
                    replaced_active_dataset = True
                else:
                    updated_env_lines.append(env_line)

            if not replaced_active_dataset:
                updated_env_lines.append(f"ACTIVE_DATASET_DIR={dataset_path}")

            env_path.write_text("\n".join(updated_env_lines).rstrip() + "\n")

            print(f"OK: Active dataset set to {dataset_name}")
            print(f"ACTIVE_DATASET_DIR={dataset_path}")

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
                status_result = tools.get_pipeline_status()
                missing_steps = status_result.get("missing_steps", [])

                missing_step_to_tool = {
                    "active dataset intake report": "generate_active_dataset_intake_report",
                    "active dataset manifest": "generate_active_dataset_manifest",
                    "standardization": "standardize_active_dataset",
                    "preprocessing": "preprocess_standardized_active_dataset",
                    "full active pipeline": "run_standardized_active_full_pipeline",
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
                    result = AVAILABLE_TOOLS[tool_name]["function"]()
                    print_tool_result(tool_name, result, verbose=verbose)

                    if isinstance(result, dict) and result.get("success") is False:
                        print("Stopping workflow because this step failed.")
                        break

                continue

            continue

        split_words = set(normalized_request.replace("-", " ").split())
        compact_request = (
            normalized_request
            .replace("-", "")
            .replace("/", "")
            .replace(" ", "")
        )

        asks_for_three_way_split = bool(
            "602020" in compact_request
            or "60/20/20" in user_request.lower()
            or {"split", "splits"} & split_words
            or {"three", "way", "split"} <= split_words
            or {"train", "test", "validation"} <= split_words
            or {"train", "test", "validate"} <= split_words
        )

        if asks_for_three_way_split:
            requested_dataset = None
            raw_request_lower = user_request.lower()
            split_words = set(re.findall(r"[a-zA-Z0-9_/-]+", raw_request_lower))

            if "arfina" in split_words or "cfishr" in split_words:
                requested_dataset = "arfina"
            elif (
                "seeing-red" in raw_request_lower
                or "seeing_red" in raw_request_lower
                or ("seeing" in split_words and "red" in split_words)
            ):
                requested_dataset = "seeing_red"

            if requested_dataset:
                dataset_result = tools.set_active_dataset(requested_dataset)
                print(dataset_result.get("message", dataset_result))

            tool_name = "create_active_three_way_split"
            result = AVAILABLE_TOOLS[tool_name]["function"]()
            print_tool_result(tool_name, result, verbose=verbose)
            continue




        summary_commands = {
            "show-arfina-summary": {
                "title": "Arfina summary",
                "subjects": 46,
                "rows": 495,
                "train_rows": 298,
                "test_rows": 95,
                "validation_rows": 102,
                "best_model": "Random Forest",
                "test_accuracy": 0.93684,
                "validation_accuracy": 0.89216,
                "vital_good_segments": 459,
                "vital_warning_segments": 36,
                "vital_failed_segments": 0,
                "mean_hr_bpm": 83.04,
                "median_hr_bpm": 82.62,
                "note": "Segment-level validation because one detected session per subject.",
            },
            "show-seeing-red-summary": {
                "title": "Seeing Red summary",
                "subjects": 14,
                "rows": 510,
                "train_rows": 305,
                "test_rows": 102,
                "validation_rows": 103,
                "best_model": "Random Forest",
                "test_accuracy": 0.61765,
                "validation_accuracy": 0.78641,
                "vital_good_segments": 496,
                "vital_warning_segments": 14,
                "vital_failed_segments": 0,
                "mean_hr_bpm": 67.33,
                "median_hr_bpm": 67.06,
                "note": "Mixed-session split while keeping subject IDs correct.",
            },
        }

        summary_target = summary_commands.get(normalized_request)

        summary_words = set(normalized_request.replace("-", " ").split())
        asks_to_show_summary = bool(
            {"show", "display", "print", "summary", "summarize", "result", "results"} & summary_words
        )

        if summary_target is None and asks_to_show_summary:
            if "arfina" in summary_words:
                summary_target = summary_commands["show-arfina-summary"]
            elif "seeing" in summary_words and "red" in summary_words:
                summary_target = summary_commands["show-seeing-red-summary"]

        if summary_target is not None:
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
            continue

        full_workflow_words = set(normalized_request.replace("-", " ").split())
        asks_to_run_full_workflow = bool(
            {"run", "do", "start", "execute"} & full_workflow_words
        ) and bool(
            {"full", "whole", "complete", "everything", "workflow", "pipeline"} & full_workflow_words
        )

        if asks_to_run_full_workflow:
            requested_dataset = None

            if "arfina" in full_workflow_words:
                requested_dataset = ("arfina", "data_private/arfina_processed/data")
            elif "seeing" in full_workflow_words and "red" in full_workflow_words:
                requested_dataset = ("seeing_red", "data_private/seeing_red_agent_ready/data")

            if requested_dataset is not None:
                dataset_name, dataset_path = requested_dataset
                os.environ["ACTIVE_DATASET_DIR"] = dataset_path

                env_path = Path(".env")
                env_lines = []
                if env_path.exists():
                    env_lines = env_path.read_text().splitlines()

                updated_env_lines = []
                replaced_active_dataset = False

                for env_line in env_lines:
                    if env_line.startswith("ACTIVE_DATASET_DIR="):
                        updated_env_lines.append(f"ACTIVE_DATASET_DIR={dataset_path}")
                        replaced_active_dataset = True
                    else:
                        updated_env_lines.append(env_line)

                if not replaced_active_dataset:
                    updated_env_lines.append(f"ACTIVE_DATASET_DIR={dataset_path}")

                env_path.write_text("\n".join(updated_env_lines).rstrip() + "\n")

                print(f"OK: Active dataset set to {dataset_name}")
                print(f"ACTIVE_DATASET_DIR={dataset_path}")

            workflow_steps = [
                "create_active_three_way_split",
                "run_active_train_pipeline",
                "run_active_validation_pipeline",
            ]

            for tool_name in workflow_steps:
                print(f"\nRunning {tool_name}...")
                result = AVAILABLE_TOOLS[tool_name]["function"]()
                print_tool_result(tool_name, result, verbose=verbose)

                if isinstance(result, dict) and result.get("success") is False:
                    print("Stopping full workflow because this step failed.")
                    break

            continue


        report_commands = {
            "show-arfina-report": [
                Path("outputs_private/active_runs/arfina_processed_data/pipeline_60_20_20/three_way_split_report.md"),
                Path("outputs_private/active_runs/arfina_processed_data/train_pipeline/train_pipeline_report.md"),
                Path("outputs_private/active_runs/arfina_processed_data/validation_pipeline/validation_pipeline_report.md"),
            ],
            "show-seeing-red-report": [
                Path("outputs_private/active_runs/seeing_red_agent_ready_data/pipeline_60_20_20_mixed_sessions/three_way_split_report.md"),
                Path("outputs_private/active_runs/seeing_red_agent_ready_data/train_pipeline_mixed_sessions/train_pipeline_report.md"),
                Path("outputs_private/active_runs/seeing_red_agent_ready_data/validation_pipeline_mixed_sessions/validation_pipeline_report.md"),
            ],
        }

        report_target = report_commands.get(normalized_request)

        report_words = set(normalized_request.replace("-", " ").split())
        asks_to_show_report = bool(
            {"show", "display", "open", "print", "report", "reports", "result", "results", "summary"} & report_words
        )

        if report_target is None and asks_to_show_report:
            if "arfina" in report_words:
                report_target = report_commands["show-arfina-report"]
            elif "seeing" in report_words and "red" in report_words:
                report_target = report_commands["show-seeing-red-report"]

        if report_target is not None:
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

            continue


        if normalized_request in EXIT_PHRASES:
            break

        request_mentions_dataset = (
            "arfina" in normalized_request
            or "cfishr" in normalized_request
            or "seeing-red" in normalized_request
            or "seeing_red" in normalized_request
            or ("seeing" in normalized_request and "red" in normalized_request)
        )

        if not request_mentions_dataset and handle_direct_command(normalized_request, verbose=verbose):
            continue

        if route_langchain_intent is not None:
            langchain_route = route_langchain_intent(user_request)
        else:
            langchain_route = None

        if langchain_route is not None:
            action = langchain_route.get("action")
            dataset = langchain_route.get("dataset")

            if dataset == "arfina":
                os.environ["ACTIVE_DATASET_DIR"] = "data_private/arfina_processed/data"
                env_path = Path(".env")
                env_text = env_path.read_text() if env_path.exists() else ""
                if "ACTIVE_DATASET_DIR=" in env_text:
                    env_text = re.sub(r"^ACTIVE_DATASET_DIR=.*$", "ACTIVE_DATASET_DIR=data_private/arfina_processed/data", env_text, flags=re.MULTILINE)
                else:
                    env_text = env_text.rstrip() + "\nACTIVE_DATASET_DIR=data_private/arfina_processed/data\n"
                env_path.write_text(env_text)
                print("OK: Active dataset set to arfina")
                print("ACTIVE_DATASET_DIR=data_private/arfina_processed/data")
            elif dataset == "seeing_red":
                os.environ["ACTIVE_DATASET_DIR"] = "data_private/seeing_red_agent_ready/data"
                env_path = Path(".env")
                env_text = env_path.read_text() if env_path.exists() else ""
                if "ACTIVE_DATASET_DIR=" in env_text:
                    env_text = re.sub(r"^ACTIVE_DATASET_DIR=.*$", "ACTIVE_DATASET_DIR=data_private/seeing_red_agent_ready/data", env_text, flags=re.MULTILINE)
                else:
                    env_text = env_text.rstrip() + "\nACTIVE_DATASET_DIR=data_private/seeing_red_agent_ready/data\n"
                env_path.write_text(env_text)
                print("OK: Active dataset set to seeing_red")
                print("ACTIVE_DATASET_DIR=data_private/seeing_red_agent_ready/data")

            if action == "switch_dataset":
                dataset_only_request = normalized_request in {
                    "arfina",
                    "use-arfina",
                    "cfishr",
                    "use-cfishr",
                    "seeing-red",
                    "use-seeing-red",
                    "seeing_red",
                    "use-seeing_red",
                }

                if dataset_only_request:
                    continue

                # Multi-intent requests such as
                # "Use Arfina and finish whatever is missing" should not stop
                # after switching datasets. Treat them as a full project workflow.
                action = "full_project_workflow"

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

            if action == "run_ppg_processing" and wants_full_project_workflow:
                action = "full_project_workflow"

            if action == "run_ppg_processing":
                tool_name = "run_standardized_active_full_pipeline"
                result = AVAILABLE_TOOLS[tool_name]["function"]()
                print_tool_result(tool_name, result, verbose=verbose)
                continue

            if action == "create_60_20_20_split":
                tool_name = "create_active_three_way_split"
                result = AVAILABLE_TOOLS[tool_name]["function"]()
                print_tool_result(tool_name, result, verbose=verbose)
                continue

            if action == "train_pipeline":
                tool_name = "run_active_train_pipeline"
                result = AVAILABLE_TOOLS[tool_name]["function"]()
                print_tool_result(tool_name, result, verbose=verbose)
                continue

            if action == "validation_pipeline":
                tool_name = "run_active_validation_pipeline"
                result = AVAILABLE_TOOLS[tool_name]["function"]()
                print_tool_result(tool_name, result, verbose=verbose)
                continue

            if action in {"full_ml_workflow", "full_project_workflow"}:
                workflow_steps = []
                if action == "full_project_workflow":
                    workflow_steps.append("run_standardized_active_full_pipeline")

                workflow_steps.extend([
                    "create_active_three_way_split",
                    "run_active_train_pipeline",
                    "run_active_validation_pipeline",
                    "generate_active_experiment_report",
                ])

                for tool_name in workflow_steps:
                    print(f"\nRunning {tool_name}...")
                    result = AVAILABLE_TOOLS[tool_name]["function"]()
                    print_tool_result(tool_name, result, verbose=verbose)

                    if isinstance(result, dict) and result.get("success") is False:
                        print("Stopping workflow because this step failed.")
                        break

                continue

            if action == "status":
                tool_name = "get_pipeline_status"
                result = AVAILABLE_TOOLS[tool_name]["function"]()
                print_tool_result(tool_name, result, verbose=verbose)
                continue

            if action == "tools":
                print_help()
                continue


        try:
            plan, overall_reason, planner_used = choose_plan_with_llm(user_request)

        except Exception as error:
            print(f"LLM planning failed: {error}")
            plan, overall_reason = choose_plan_manual_fallback()
            planner_used = "manual fallback"

        if planner_used != "manual fallback":
            try:
                log_agent_decision(
                    user_request=user_request,
                    planner_used=planner_used,
                    overall_reason=overall_reason,
                    plan=plan,
                )
            except Exception as error:
                if verbose:
                    print(f"Could not save decision log: {error}")

        run_workflow_plan(
            plan,
            verbose=verbose,
            planner_used=planner_used,
            overall_reason=overall_reason,
        )


if __name__ == "__main__":
    main()