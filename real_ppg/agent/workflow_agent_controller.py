from pathlib import Path
import argparse
import json
import os
import re
import urllib.error
import urllib.request

try:
    from real_ppg import tools
except ModuleNotFoundError:
    import tools

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config

try:
    from real_ppg.agent.direct_commands import DIRECT_TOOL_COMMANDS
except ModuleNotFoundError:
    from direct_commands import DIRECT_TOOL_COMMANDS

try:
    from real_ppg.agent.request_handlers import (
        handle_dataset_switch,
        handle_report_request,
        handle_summary_request,
    )
except ModuleNotFoundError:
    from request_handlers import (
        handle_dataset_switch,
        handle_report_request,
        handle_summary_request,
    )

try:
    from google import genai
except ImportError:
    genai = None

try:
    from real_ppg.agent import reasoner
    from real_ppg.agent.observation import Observation
    from real_ppg.agent.session_memory import SessionMemory
    from real_ppg.agent.task_manager import TaskManager, TaskStatus
except ModuleNotFoundError:
    import reasoner
    from observation import Observation
    from session_memory import SessionMemory
    from task_manager import TaskManager, TaskStatus

try:
    from real_ppg.agent.workflow_runner import (
        print_tool_result,
    )
except ModuleNotFoundError:
    from workflow_runner import (
        print_tool_result,
    )

try:
    from real_ppg.tools.tool_registry import AVAILABLE_TOOLS
except ModuleNotFoundError:
    from tool_registry import AVAILABLE_TOOLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


def get_gemini_api_key():
    load_env_file()

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Missing Gemini API key. Add GEMINI_API_KEY=your_key_here to .env"
        )

    return api_key


def call_reasoner_llm(prompt):
    provider = get_llm_provider()

    if provider == "ollama":
        return call_ollama_reasoner(prompt)

    if provider == "gemini":
        return call_gemini_reasoner(prompt)

    raise RuntimeError(
        f"Unknown LLM_PROVIDER={provider}. Use 'ollama' or 'gemini'."
    )


def call_ollama_reasoner(prompt):
    load_env_file()

    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
    model_name = os.getenv("OLLAMA_MODEL", "gemma3:1b")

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

    return content


def call_gemini_reasoner(prompt):
    if genai is None:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install -U google-genai"
        )

    api_key = get_gemini_api_key()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )

    return response.text


def result_success(result):
    if hasattr(result, "success"):
        return bool(result.success)

    if isinstance(result, dict):
        return result.get("success") is not False

    return True


def result_raw(result):
    return result.raw if hasattr(result, "raw") else result


def result_summary(result):
    if hasattr(result, "summary"):
        return result.summary

    if isinstance(result, dict):
        return result.get("message", "")

    return str(result)


def path_exists(path):
    return Path(path).exists()


def directory_has_files(path, pattern="*"):
    path = Path(path)

    return path.exists() and any(path.glob(pattern))


def tool_raw_result(tool_result):
    return tool_result.raw if hasattr(tool_result, "raw") else tool_result


def build_workflow_state():
    active_run_dir = tools.get_active_run_dir()
    outputs = tools.expected_outputs()

    try:
        compatibility_result = tool_raw_result(tools.check_active_dataset_compatibility())
    except Exception as error:
        compatibility_result = {
            "success": False,
            "error": str(error),
        }

    standardized_data_dir = active_run_dir / config.STANDARDIZED_DIR_NAME / config.DATA_DIR_NAME
    preprocessed_data_dir = active_run_dir / config.PREPROCESSED_DIR_NAME / config.PREPROCESSED_DIR_NAME
    pipeline_root = active_run_dir / config.PIPELINE_DIR_NAME
    split_root = active_run_dir / config.THREE_WAY_SPLIT_DIR_NAME
    train_pipeline_dir = active_run_dir / config.TRAIN_PIPELINE_DIR_NAME
    validation_pipeline_dir = active_run_dir / config.VALIDATION_PIPELINE_DIR_NAME
    train_best_model_path = train_pipeline_dir / config.BEST_MODEL_FILENAME
    train_model_results_path = train_pipeline_dir / config.MODEL_RESULTS_FILENAME
    train_feature_schema_path = train_pipeline_dir / config.FEATURE_SCHEMA_FILENAME
    train_report_path = active_run_dir / config.TRAIN_PIPELINE_DIR_NAME / config.TRAIN_PIPELINE_REPORT_FILENAME
    validation_predictions_path = validation_pipeline_dir / "validation_predictions.csv"
    validation_report_path = validation_pipeline_dir / config.VALIDATION_PIPELINE_REPORT_FILENAME

    artifacts = {
        "inspection": outputs["intake_report"],
        "manifest": outputs["manifest"],
        "standardized": standardized_data_dir,
        "preprocessed": preprocessed_data_dir,
        "pipeline": pipeline_root / config.PPG_SEGMENT_FEATURES_FILENAME,
        "split": split_root / config.SPLITS_DIR_NAME / config.VALIDATION_FEATURES_FILENAME,
        "training": train_report_path,
        "train_best_model": train_best_model_path,
        "train_model_results": train_model_results_path,
        "train_feature_schema": train_feature_schema_path,
        "validation": validation_report_path,
        "validation_predictions": validation_predictions_path,
        "vital_signs": outputs["vital_signs_report"],
        "authentication": outputs["authentication_report"],
        "protocol_check": outputs["protocol_report"],
        "experiment_report": outputs["active_experiment_report"],
    }

    state = {
        "inspection": path_exists(artifacts["inspection"]),
        "compatibility": bool(
            isinstance(compatibility_result, dict)
            and compatibility_result.get("success")
            and compatibility_result.get("compatible")
        ),
        "manifest": path_exists(artifacts["manifest"]),
        "standardized": directory_has_files(artifacts["standardized"], "*.csv"),
        "preprocessed": directory_has_files(artifacts["preprocessed"], "*.csv"),
        "pipeline": path_exists(artifacts["pipeline"]),
        "split": path_exists(artifacts["split"]),
        "training": all(
            path_exists(path)
            for path in [
                artifacts["train_best_model"],
                artifacts["train_model_results"],
                artifacts["train_feature_schema"],
            ]
        ),
        "validation": path_exists(artifacts["validation"]) and path_exists(artifacts["validation_predictions"]),
        "vital_signs": path_exists(artifacts["vital_signs"]),
        "authentication": path_exists(artifacts["authentication"]),
        "protocol_check": path_exists(artifacts["protocol_check"]),
        "experiment_report": path_exists(artifacts["experiment_report"]),
        "artifacts": {
            name: {
                "path": tools.relative_path(path),
                "exists": path_exists(path),
            }
            for name, path in artifacts.items()
        },
        "compatibility_details": {
            "status": compatibility_result.get("compatibility") if isinstance(compatibility_result, dict) else None,
            "file_count": compatibility_result.get("possible_ppg_file_count") if isinstance(compatibility_result, dict) else None,
            "subjects": compatibility_result.get("subject_count") if isinstance(compatibility_result, dict) else None,
        },
    }

    return state


def make_observation(tool_name, result):
    raw = result_raw(result)
    content = {
        "tool": tool_name,
        "success": result_success(result),
        "summary": result_summary(result),
        "result": raw,
    }

    return Observation(source="tool", content=content)


def execute_tool_once(tool_name, verbose=False):
    tool_function = AVAILABLE_TOOLS[tool_name]["function"]
    result = tool_function()
    print_tool_result(tool_name, result, verbose=verbose)
    return result


def required_workflow_stages(user_goal):
    goal_words = set(re.findall(r"[a-z0-9]+", user_goal.lower()))

    full_workflow_words = {
        "all",
        "complete",
        "entire",
        "every",
        "everything",
        "missing",
        "workflow",
        "zero",
    }

    if goal_words & full_workflow_words:
        return [
            "inspection",
            "compatibility",
            "manifest",
            "standardized",
            "preprocessed",
            "pipeline",
            "split",
            "training",
            "validation",
            "vital_signs",
            "authentication",
            "protocol_check",
            "experiment_report",
        ]

    if {"authentication", "authenticate"} & goal_words:
        return [
            "inspection",
            "compatibility",
            "manifest",
            "standardized",
            "preprocessed",
            "pipeline",
            "authentication",
        ]

    if {"pipeline", "preprocess"} & goal_words:
        return [
            "inspection",
            "compatibility",
            "manifest",
            "standardized",
            "preprocessed",
            "pipeline",
        ]

    if {"vital", "signs"} <= goal_words:
        return [
            "inspection",
            "compatibility",
            "manifest",
            "standardized",
            "preprocessed",
            "pipeline",
            "vital_signs",
        ]

    if "report" in goal_words:
        return [
            "inspection",
            "compatibility",
            "manifest",
            "standardized",
            "preprocessed",
            "pipeline",
            "experiment_report",
        ]

    return []


def unfinished_required_stages(workflow_state, required_stages):
    return [stage for stage in required_stages if not workflow_state.get(stage)]


def tool_indicates_goal_completed(user_goal, tool_name, result):
    if not result_success(result):
        return False

    goal_words = set(re.findall(r"[a-z0-9]+", user_goal.lower()))

    completion_tools = {
        "authentication": "evaluate_active_authentication",
        "authenticate": "evaluate_active_authentication",
        "standardize": "standardize_active_dataset",
        "standardized": "standardize_active_dataset",
        "preprocess": "preprocess_standardized_active_dataset",
        "pipeline": "run_standardized_active_full_pipeline",
        "report": "generate_active_experiment_report",
        "vital": "extract_active_vital_signs",
        "status": "get_pipeline_status",
        "compat": "check_active_dataset_compatibility",
        "compatible": "check_active_dataset_compatibility",
        "manifest": "generate_active_dataset_manifest",
    }

    for word, completing_tool in completion_tools.items():
        if word in goal_words and tool_name == completing_tool:
            return True

    raw = result_raw(result)

    if tool_name == "recommend_next_step" and isinstance(raw, dict):
        return not raw.get("missing_steps")

    return False


def run_iterative_reasoner(user_goal, verbose=False, max_iterations=20):
    memory = SessionMemory()
    task_manager = TaskManager()
    invalid_tools = set()
    required_stages = required_workflow_stages(user_goal)

    for _ in range(max_iterations):
        workflow_state = build_workflow_state()
        missing_required = unfinished_required_stages(workflow_state, required_stages)
        workflow_state_for_reasoner = {
            **workflow_state,
            "required_stages": required_stages,
            "missing_required_stages": missing_required,
        }

        if required_stages and not missing_required:
            print("Workflow already complete. No missing required stages.")
            break

        try:
            action = reasoner.next_action(
                goal=user_goal,
                workflow_state=workflow_state_for_reasoner,
                session_memory=memory,
                completed_tasks=task_manager.completed_tasks(),
                pending_tasks=task_manager.pending_tasks(),
                last_observation=memory.recent_observations(1)[0] if memory.recent_observations(1) else None,
                available_tools=AVAILABLE_TOOLS,
                llm=call_reasoner_llm,
            )
        except Exception as error:
            print(f"Reasoner failed: {error}")
            memory.add_observation(
                Observation(
                    source="reasoner",
                    content={
                        "success": False,
                        "message": f"Reasoner failed: {error}",
                        "missing_required_stages": missing_required,
                    },
                )
            )
            continue

        if action is None:
            print("No next action selected.")
            print("Asking the reasoner again.")
            memory.add_observation(
                Observation(
                    source="reasoner",
                    content={
                        "success": False,
                        "message": "No next action selected. Required workflow stages are still incomplete.",
                        "missing_required_stages": missing_required,
                    },
                )
            )
            continue

        completed_tool_names = {task.description for task in task_manager.completed_tasks()}

        if action.tool not in AVAILABLE_TOOLS:
            print(f"Reasoner selected unknown tool: {action.tool}")
            print("Asking the reasoner again.")
            invalid_tools.add(action.tool)
            memory.add_observation(
                Observation(
                    source="reasoner",
                    content={
                        "success": False,
                        "message": f"Unknown tool: {action.tool}",
                        "invalid_tools": sorted(invalid_tools),
                    },
                )
            )
            continue

        if action.tool in completed_tool_names:
            print(f"Reasoner selected already completed tool: {action.tool}")
            print("Asking the reasoner again.")
            memory.add_observation(
                Observation(
                    source="reasoner",
                    content={
                        "success": False,
                        "message": f"Tool already completed: {action.tool}. Choose a different unfinished action.",
                        "completed_tools": sorted(completed_tool_names),
                    },
                )
            )
            continue

        print()
        print("Reason:")
        print(action.reason)
        print()
        print("Next action:")
        print(action.tool)
        print()

        task = task_manager.add_task(action.tool, metadata={"reason": action.reason})
        task_manager.update_status(task.id, TaskStatus.RUNNING)

        try:
            result = execute_tool_once(action.tool, verbose=verbose)
        except Exception as error:
            print(f"FAILED: {action.tool}")
            print(str(error))
            result = {
                "success": False,
                "message": str(error),
            }

        observation = make_observation(action.tool, result)
        observation.task_id = task.id
        memory.add_observation(observation)

        if result_success(result):
            task_manager.update_status(task.id, TaskStatus.COMPLETED, result=result_raw(result))
        else:
            task_manager.update_status(task.id, TaskStatus.FAILED, result=result_raw(result))
            continue

        workflow_state = build_workflow_state()
        missing_required = unfinished_required_stages(workflow_state, required_stages)

        if required_stages and not missing_required:
            break
    else:
        print("Maximum reasoning iterations reached.")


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


def handle_direct_command(command, verbose):
    command = command.lower().strip()

    if command == "help":
        print_help()
        return True

    if command == "tools":
        print_tools()
        return True

    if command in DIRECT_TOOL_COMMANDS:
        tool_name = DIRECT_TOOL_COMMANDS[command]

        execute_tool_once(tool_name, verbose=verbose)

        return True

    return False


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

        if handle_dataset_switch(
            normalized_request,
            tools_module=tools,
            available_tools=AVAILABLE_TOOLS,
            print_tool_result=print_tool_result,
            verbose=verbose,
        ):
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

            if config.DATASET_ARFINA in split_words or config.DATASET_CFISHR in split_words:
                requested_dataset = config.DATASET_ARFINA
            elif (
                "seeing-red" in raw_request_lower
                or config.DATASET_SEEING_RED in raw_request_lower
                or ("seeing" in split_words and "red" in split_words)
            ):
                requested_dataset = config.DATASET_SEEING_RED

            if requested_dataset:
                dataset_result = tools.set_active_dataset(requested_dataset)
                print(dataset_result.get("message", dataset_result))

            tool_name = "create_active_three_way_split"
            result = AVAILABLE_TOOLS[tool_name]["function"]()
            print_tool_result(tool_name, result, verbose=verbose)
            continue




        if handle_summary_request(normalized_request):
            continue

        full_workflow_words = set(normalized_request.replace("-", " ").split())
        asks_to_run_full_workflow = bool(
            {"run", "do", "start", "starting", "execute", "complete", "finish"} & full_workflow_words
        ) and bool(
            {"full", "whole", "complete", "everything", "workflow", "pipeline", "zero", "missing"} & full_workflow_words
        )

        if asks_to_run_full_workflow:
            requested_dataset = None

            if config.DATASET_ARFINA in full_workflow_words:
                requested_dataset = config.DATASET_ARFINA
            elif "seeing" in full_workflow_words and "red" in full_workflow_words:
                requested_dataset = config.DATASET_SEEING_RED

            if requested_dataset is not None:
                handle_dataset_switch(normalized_request, dataset_name=requested_dataset)

            run_iterative_reasoner(user_request, verbose=verbose)
            continue


        if handle_report_request(normalized_request):
            continue


        if normalized_request in EXIT_PHRASES:
            break

        request_mentions_dataset = (
            config.DATASET_ARFINA in normalized_request
            or config.DATASET_CFISHR in normalized_request
            or "seeing-red" in normalized_request
            or config.DATASET_SEEING_RED in normalized_request
            or ("seeing" in normalized_request and "red" in normalized_request)
        )

        if not request_mentions_dataset and handle_direct_command(normalized_request, verbose=verbose):
            continue

        run_iterative_reasoner(user_request, verbose=verbose)


if __name__ == "__main__":
    main()
