from dataclasses import dataclass, field, is_dataclass
from datetime import datetime
import json
import re
from typing import Any, Dict, Iterable, Optional


@dataclass
class NextAction:
    tool: str
    reason: str
    payload: Dict[str, Any] = field(default_factory=dict)


def build_reasoning_prompt(
    user_goal,
    workflow_state=None,
    session_memory=None,
    completed_tasks=None,
    pending_tasks=None,
    last_observation=None,
    available_tools=None,
):
    return "\n\n".join(
        [
            "You are an iterative reasoning agent.",
            "Choose exactly one next action. Do not create a multi-step plan. Do not execute tools.",
            "The completed tasks section is a denylist: never select any tool listed there.",
            "Use workflow state as the source of truth for pipeline progress.",
            "Do not choose status-check tools when workflow state already provides progress.",
            _section("User goal", _format_value(user_goal)),
            _section("Workflow state", _format_value(workflow_state or {})),
            _section("Completed tasks", _format_items(completed_tasks)),
            _section("Pending tasks", _format_items(pending_tasks)),
            _section("Last observation", _format_value(last_observation)),
            _section("Session memory", _format_value(_session_memory_summary(session_memory))),
            _section("Available tools", _format_available_tools(available_tools)),
            'What is the single best next action?\n\nReturn ONLY JSON:\n{\n  "tool": "...",\n  "reason": "..."\n}',
        ]
    )


def next_action(
    user_goal=None,
    goal=None,
    workflow_state=None,
    session_memory=None,
    completed_tasks=None,
    pending_tasks=None,
    last_observation=None,
    available_tools=None,
    llm=None,
):
    if user_goal is None:
        user_goal = goal

    if llm is None:
        return None

    prompt = build_reasoning_prompt(
        user_goal=user_goal,
        workflow_state=workflow_state,
        session_memory=session_memory,
        completed_tasks=completed_tasks,
        pending_tasks=pending_tasks,
        last_observation=last_observation,
        available_tools=available_tools,
    )

    try:
        response = _call_llm(llm, prompt)
        parsed = _parse_json_response(response)
    except Exception:
        return None

    tool = parsed.get("tool")
    reason = parsed.get("reason")

    if not tool or not reason:
        return None

    completed_tool_names = _completed_tool_names(completed_tasks)
    required_fallback = _fallback_from_missing_required(workflow_state, completed_tool_names, available_tools)

    if required_fallback is not None:
        selected_stage = _tool_stage_name(tool)
        fallback_stage = _tool_stage_name(required_fallback.tool)

        if selected_stage != fallback_stage:
            return required_fallback

    if tool in completed_tool_names or _tool_stage_complete(tool, workflow_state):
        fallback_action = _fallback_next_action(
            user_goal=user_goal,
            workflow_state=workflow_state,
            completed_tool_names=completed_tool_names,
            available_tools=available_tools,
        )

        if fallback_action is not None:
            return fallback_action

        return None

    return NextAction(tool=str(tool), reason=str(reason))


def _call_llm(llm, prompt):
    if callable(llm):
        return llm(prompt)

    if hasattr(llm, "invoke"):
        response = llm.invoke(prompt)
    elif hasattr(llm, "generate"):
        response = llm.generate(prompt)
    else:
        return None

    return getattr(response, "content", response)


def _parse_json_response(response):
    if response is None:
        raise ValueError("Empty LLM response.")

    if isinstance(response, bytes):
        response = response.decode("utf-8")

    if not isinstance(response, str):
        response = str(response)

    return json.loads(response.strip())


def _section(title, body):
    return f"{title}:\n{body}"


def _session_memory_summary(session_memory):
    if session_memory is None:
        return "No session memory."

    observations = getattr(session_memory, "observations", None)

    if observations is None:
        return session_memory

    return {
        "observation_count": len(observations),
        "recent_observations": [_summarize_observation(item) for item in observations[-5:]],
    }


def _format_available_tools(available_tools):
    if not available_tools:
        return "No available tools."

    lines = []

    for name, tool_info in available_tools.items():
        description = ""

        if isinstance(tool_info, dict):
            description = tool_info.get("description", "")
        else:
            description = getattr(tool_info, "description", "")

        if description:
            lines.append(f"- {name}: {description}")
        else:
            lines.append(f"- {name}")

    return "\n".join(lines)


def _format_items(items):
    items = list(_iter_items(items))

    if not items:
        return "None."

    lines = []

    for item in items:
        summary = _summarize_item(item)

        if isinstance(summary, str):
            lines.append(f"- {summary}")
        else:
            lines.append(f"- {_format_value(summary)}")

    return "\n".join(lines)


def _iter_items(items) -> Iterable[Any]:
    if items is None:
        return []

    if isinstance(items, dict):
        return items.values()

    if isinstance(items, (str, bytes)):
        return [items]

    try:
        return list(items)
    except TypeError:
        return [items]


def _format_value(value):
    value = _to_json_safe(value)

    if isinstance(value, str):
        return value

    return json.dumps(value, indent=2, sort_keys=True)


def _to_json_safe(value):
    if value is None:
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, datetime):
        return value.isoformat()

    if is_dataclass(value):
        return _to_json_safe(_summarize_item(value))

    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(item) for item in value]

    return str(value)


def _summarize_item(value):
    if value.__class__.__name__ == "Task":
        return str(getattr(value, "description", value))

    if value.__class__.__name__ == "Observation":
        return _summarize_observation(value)

    return value


def _summarize_observation(observation):
    content = getattr(observation, "content", None)

    if isinstance(content, dict):
        result = content.get("result")
        summary = {
            "source": getattr(observation, "source", None),
            "task_id": getattr(observation, "task_id", None),
            "tool": content.get("tool"),
            "success": content.get("success"),
            "summary": content.get("summary") or content.get("message"),
        }

        if isinstance(result, dict):
            for key in [
                "recommended_next_step",
                "recommendation",
                "missing_steps",
                "completed_steps",
                "outputs",
            ]:
                if key in result:
                    summary[key] = result[key]

        return summary

    return {
        "source": getattr(observation, "source", None),
        "task_id": getattr(observation, "task_id", None),
        "content": content,
    }


def _completed_tool_names(completed_tasks):
    names = set()

    for task in _iter_items(completed_tasks):
        if task.__class__.__name__ == "Task":
            names.add(str(getattr(task, "description", "")))
        elif isinstance(task, str):
            names.add(task)

    return {name for name in names if name}


def _fallback_next_action(user_goal, workflow_state, completed_tool_names, available_tools):
    available_tools = available_tools or {}
    goal_words = set(re.findall(r"[a-z0-9]+", str(user_goal or "").lower()))
    workflow_state = workflow_state or {}

    ordered_tools = []

    if "authentication" in goal_words or "authenticate" in goal_words:
        ordered_tools = [
            "generate_active_dataset_intake_report",
            "check_active_dataset_compatibility",
            "generate_active_dataset_manifest",
            "standardize_active_dataset",
            "preprocess_standardized_active_dataset",
            "run_standardized_active_full_pipeline",
            "evaluate_active_authentication",
        ]
    elif "pipeline" in goal_words or "preprocess" in goal_words:
        ordered_tools = [
            "generate_active_dataset_intake_report",
            "check_active_dataset_compatibility",
            "generate_active_dataset_manifest",
            "standardize_active_dataset",
            "preprocess_standardized_active_dataset",
            "run_standardized_active_full_pipeline",
        ]
    elif "workflow" in goal_words or "everything" in goal_words or "entire" in goal_words or "zero" in goal_words:
        ordered_tools = [
            "generate_active_dataset_intake_report",
            "check_active_dataset_compatibility",
            "generate_active_dataset_manifest",
            "standardize_active_dataset",
            "preprocess_standardized_active_dataset",
            "run_standardized_active_full_pipeline",
            "create_active_three_way_split",
            "run_active_train_pipeline",
            "run_active_validation_pipeline",
            "extract_active_vital_signs",
            "evaluate_active_authentication",
            "check_evaluation_protocol",
            "generate_active_experiment_report",
        ]

    if not ordered_tools:
        return None

    stage_for_tool = {
        "check_active_dataset_compatibility": "compatibility",
        "generate_active_dataset_manifest": "manifest",
        "standardize_active_dataset": "standardized",
        "preprocess_standardized_active_dataset": "preprocessed",
        "run_standardized_active_full_pipeline": "pipeline",
        "create_active_three_way_split": "split",
        "run_active_train_pipeline": "training",
        "run_active_validation_pipeline": "validation",
        "extract_active_vital_signs": "vital_signs",
        "evaluate_active_authentication": "authentication",
        "check_evaluation_protocol": "protocol_check",
        "generate_active_experiment_report": "experiment_report",
    }

    for tool_name in ordered_tools:
        stage_name = stage_for_tool.get(tool_name)
        stage_complete = bool(workflow_state.get(stage_name))

        if stage_complete:
            continue

        if tool_name in available_tools and tool_name not in completed_tool_names:
            return NextAction(
                tool=tool_name,
                reason="Workflow state shows this is the next unfinished prerequisite.",
            )

    return None


def _fallback_from_missing_required(workflow_state, completed_tool_names, available_tools):
    if not isinstance(workflow_state, dict):
        return None

    missing_required = workflow_state.get("missing_required_stages") or []
    available_tools = available_tools or {}

    for stage_name in missing_required:
        tool_name = _tool_for_stage(stage_name)

        if not tool_name:
            continue

        if tool_name in completed_tool_names:
            continue

        if tool_name not in available_tools:
            continue

        return NextAction(
            tool=tool_name,
            reason="Workflow state shows this is the next unfinished required stage.",
        )

    return None


def _tool_for_stage(stage_name):
    return {
        "inspection": "generate_active_dataset_intake_report",
        "compatibility": "check_active_dataset_compatibility",
        "manifest": "generate_active_dataset_manifest",
        "standardized": "standardize_active_dataset",
        "preprocessed": "preprocess_standardized_active_dataset",
        "pipeline": "run_standardized_active_full_pipeline",
        "split": "create_active_three_way_split",
        "training": "run_active_train_pipeline",
        "validation": "run_active_validation_pipeline",
        "vital_signs": "extract_active_vital_signs",
        "authentication": "evaluate_active_authentication",
        "protocol_check": "check_evaluation_protocol",
        "experiment_report": "generate_active_experiment_report",
    }.get(stage_name)


def _tool_stage_name(tool_name):
    return {
        "get_pipeline_status": "__workflow_state_provided__",
        "inspect_active_dataset": "inspection",
        "generate_active_dataset_intake_report": "inspection",
        "check_active_dataset_compatibility": "compatibility",
        "generate_active_dataset_manifest": "manifest",
        "standardize_active_dataset": "standardized",
        "preprocess_standardized_active_dataset": "preprocessed",
        "run_standardized_active_full_pipeline": "pipeline",
        "create_active_three_way_split": "split",
        "run_active_train_pipeline": "training",
        "run_active_validation_pipeline": "validation",
        "extract_active_vital_signs": "vital_signs",
        "evaluate_active_authentication": "authentication",
        "check_evaluation_protocol": "protocol_check",
        "generate_active_experiment_report": "experiment_report",
    }.get(tool_name)


def _tool_stage_complete(tool_name, workflow_state):
    stage_name = _tool_stage_name(tool_name)

    if not stage_name or not isinstance(workflow_state, dict):
        return False

    if stage_name == "__workflow_state_provided__":
        return bool(workflow_state)

    return bool(workflow_state.get(stage_name))
