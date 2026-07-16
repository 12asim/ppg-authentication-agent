from pathlib import Path
import json
import os
import re
import subprocess

try:
    from real_ppg import config
    from real_ppg import dataset_manager
    from real_ppg.common.tool_result import ToolResult
except ModuleNotFoundError:
    import config
    import dataset_manager
    from common.tool_result import ToolResult


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_command(command):
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PROJECT_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(PROJECT_ROOT)
    )

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )

    return {
        "success": result.returncode == 0,
        "command": " ".join(command),
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def relative_path(path):
    path = Path(path)

    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def safe_dataset_name(value):
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value)
    value = value.strip("_")
    return value or "active_dataset"


def get_active_dataset_dir():
    raw_path = dataset_manager.get_active_dataset(
        default=dataset_manager.get_dataset_path(config.DATASET_ARFINA),
    )

    path = Path(raw_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


def get_active_dataset_name():
    dataset_dir = get_active_dataset_dir()

    if dataset_dir.name.lower() == config.DATA_DIR_NAME and dataset_dir.parent.name:
        return safe_dataset_name(f"{dataset_dir.parent.name}_data")

    return safe_dataset_name(dataset_dir.name)


def get_active_run_dir():
    return PROJECT_ROOT / config.OUTPUTS_PRIVATE_DIR / config.ACTIVE_RUNS_DIR / get_active_dataset_name()


def parse_stdout_json(command_result):
    try:
        return json.loads(command_result.get("stdout", "{}"))
    except Exception:
        return {}


def raw_result(result):
    return result.raw if isinstance(result, ToolResult) else result


def result_get(result, key, default=None):
    raw = raw_result(result)

    if isinstance(raw, dict):
        return raw.get(key, default)

    return default


def result_success(result):
    raw = raw_result(result)

    if isinstance(result, ToolResult):
        return result.success

    if isinstance(raw, dict):
        return raw.get("success") is not False

    return True


def selected_values(raw, specs):
    values = {}

    for spec in specs:
        if len(spec) == 2:
            key, label = spec
            transform = None
        else:
            key, label, transform = spec

        value = raw.get(key) if isinstance(raw, dict) else None

        if transform is not None:
            value = transform(value)

        values[label] = value

    return values


def selected_artifacts(raw, specs):
    return selected_values(raw, specs)


def command_warnings(raw):
    warnings = []

    if not isinstance(raw, dict):
        return warnings

    if raw.get("success") is False and raw.get("stderr"):
        stderr_lines = str(raw["stderr"]).strip().splitlines()
        if stderr_lines:
            warnings.append(stderr_lines[-1])

    return warnings


def make_tool_result(
    raw,
    title,
    metrics=None,
    artifacts=None,
    warnings=None,
    recommendations=None,
    summary=None,
):
    raw = raw_result(raw)
    raw = raw if isinstance(raw, dict) else {"success": True, "value": raw}
    success = bool(raw.get("success"))

    if summary is None:
        summary = raw.get("message")

    if summary is None:
        summary = f"{title} completed." if success else f"{title} failed."

    all_warnings = []

    if warnings:
        all_warnings.extend(str(item) for item in warnings if item)

    all_warnings.extend(command_warnings(raw))

    return ToolResult(
        success=success,
        title=title,
        summary=summary,
        metrics=metrics or {},
        artifacts=artifacts or {},
        warnings=all_warnings,
        recommendations=[str(item) for item in recommendations or [] if item],
        raw=raw,
    )
