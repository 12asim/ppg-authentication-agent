#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / "venv" / "bin" / "python"
AGENT_MODULE = "real_ppg.agent.workflow_agent_controller"
COMMANDS = [
    "status",
    "tools",
    "inspect active",
    "compat",
    "arfina",
    "status",
    "run the full active pipeline",
    "experiment-report",
    "vital-signs",
    "authentication",
    "quit",
]
FAIL_MARKERS = [
    "Traceback (most recent call last)",
    "FAILED:",
    "ERROR:",
    "LLM planning failed:",
]


class StreamCapture:
    def __init__(self, stream):
        self.stream = stream
        self.parts: list[str] = []
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._read, daemon=True)

    def start(self):
        self.thread.start()

    def _read(self):
        while True:
            chunk = self.stream.read(1)
            if not chunk:
                break
            with self.lock:
                self.parts.append(chunk)

    def text(self):
        with self.lock:
            return "".join(self.parts)

    def length(self):
        with self.lock:
            return sum(len(part) for part in self.parts)

    def slice_from(self, start):
        return self.text()[start:]


def elapsed(start):
    return f"{time.monotonic() - start:.2f}s"


def print_step(status, label, start, detail=""):
    suffix = f" ({elapsed(start)})"
    if detail:
        suffix += f" - {detail}"
    print(f"[{status}] {label}{suffix}", flush=True)


def fail(label, start, stderr="", output="", returncode=None):
    print_step("FAIL", label, start, f"returncode={returncode}" if returncode is not None else "")
    if output:
        print("\n--- stdout/output ---")
        print(output[-8000:])
    if stderr:
        print("\n--- stderr ---")
        print(stderr[-8000:])
    sys.exit(1)


def run_venv_python(args, label, timeout=120):
    start = time.monotonic()
    result = subprocess.run(
        [str(VENV_PYTHON), *args],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        fail(label, start, stderr=result.stderr, output=result.stdout, returncode=result.returncode)

    print_step("PASS", label, start)
    return result


def verify_venv():
    start = time.monotonic()
    if not VENV_PYTHON.exists():
        fail("project virtual environment", start, stderr=f"Missing interpreter: {VENV_PYTHON}")
    print_step("PASS", "project virtual environment", start, str(VENV_PYTHON))


def verify_imports():
    code = """
import importlib

controller = importlib.import_module("real_ppg.agent.workflow_agent_controller")
registry = importlib.import_module("real_ppg.tools.tool_registry")

if not hasattr(registry, "AVAILABLE_TOOLS"):
    raise SystemExit("AVAILABLE_TOOLS is missing")

if not isinstance(registry.AVAILABLE_TOOLS, dict):
    raise SystemExit("AVAILABLE_TOOLS is not a dictionary")

for tool_name, tool_info in registry.AVAILABLE_TOOLS.items():
    tool_function = tool_info.get("function")
    if not callable(tool_function):
        raise SystemExit(f"Registered tool is not callable: {tool_name}")

print(f"registered_tools={len(registry.AVAILABLE_TOOLS)}")
print(f"controller_main_callable={callable(getattr(controller, 'main', None))}")
"""
    run_venv_python(["-c", code], "imports and AVAILABLE_TOOLS")


def has_failure_marker(output):
    return next((marker for marker in FAIL_MARKERS if marker in output), None)


def wait_for_prompt(stdout_capture, prompt_count, timeout):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if stdout_capture.text().count("> ") >= prompt_count:
            return True
        time.sleep(0.05)

    return False


def run_agent_commands(command_timeout):
    label = f"agent subprocess: python -m {AGENT_MODULE}"
    start = time.monotonic()
    process = subprocess.Popen(
        [str(VENV_PYTHON), "-m", AGENT_MODULE],
        cwd=PROJECT_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=0,
    )

    stdout_capture = StreamCapture(process.stdout)
    stderr_capture = StreamCapture(process.stderr)
    stdout_capture.start()
    stderr_capture.start()

    try:
        if not wait_for_prompt(stdout_capture, prompt_count=1, timeout=command_timeout):
            fail(
                label,
                start,
                stderr=stderr_capture.text(),
                output=stdout_capture.text(),
                returncode=process.poll(),
            )

        print_step("PASS", label, start)

        for command in COMMANDS:
            command_start = time.monotonic()
            stdout_start = stdout_capture.length()
            stderr_start = stderr_capture.length()
            prompt_before = stdout_capture.text().count("> ")

            process.stdin.write(command + "\n")
            process.stdin.flush()

            if command == "quit":
                try:
                    returncode = process.wait(timeout=command_timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
                    fail(
                        f"command: {command}",
                        command_start,
                        stderr=stderr_capture.slice_from(stderr_start),
                        output=stdout_capture.slice_from(stdout_start),
                        returncode=process.poll(),
                    )

                if returncode != 0:
                    fail(
                        f"command: {command}",
                        command_start,
                        stderr=stderr_capture.slice_from(stderr_start),
                        output=stdout_capture.slice_from(stdout_start),
                        returncode=returncode,
                    )

                print_step("PASS", f"command: {command}", command_start)
                break

            if not wait_for_prompt(stdout_capture, prompt_count=prompt_before + 1, timeout=command_timeout):
                process.kill()
                fail(
                    f"command: {command}",
                    command_start,
                    stderr=stderr_capture.slice_from(stderr_start),
                    output=stdout_capture.slice_from(stdout_start),
                    returncode=process.poll(),
                )

            command_output = stdout_capture.slice_from(stdout_start)
            command_stderr = stderr_capture.slice_from(stderr_start)
            marker = has_failure_marker(command_output)

            if marker:
                fail(
                    f"command: {command}",
                    command_start,
                    stderr=command_stderr,
                    output=command_output,
                    returncode=process.poll(),
                )

            print_step("PASS", f"command: {command}", command_start)
    finally:
        if process.poll() is None:
            process.kill()


def main():
    parser = argparse.ArgumentParser(description="Run the Real PPG agent smoke test.")
    parser.add_argument(
        "--command-timeout",
        type=float,
        default=300.0,
        help="Seconds to wait for each agent command before failing.",
    )
    args = parser.parse_args()

    total_start = time.monotonic()

    verify_venv()
    verify_imports()
    run_agent_commands(command_timeout=args.command_timeout)

    print(f"Total time: {elapsed(total_start)}")
    print("==================================")
    print("REAL PPG AGENT SMOKE TEST PASSED")
    print("==================================")


if __name__ == "__main__":
    main()
