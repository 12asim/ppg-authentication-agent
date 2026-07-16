import json
import os
import re
import urllib.error
import urllib.request

try:
    from google import genai
except ImportError:
    genai = None


AVAILABLE_TOOLS = None
build_runtime_context = None
load_env_file = None
get_llm_provider = None
get_gemini_api_key = None


def configure_workflow_planner(
    available_tools,
    runtime_context_builder,
    env_loader,
    llm_provider_getter,
    gemini_api_key_getter,
):
    global AVAILABLE_TOOLS
    global build_runtime_context
    global load_env_file
    global get_llm_provider
    global get_gemini_api_key

    AVAILABLE_TOOLS = available_tools
    build_runtime_context = runtime_context_builder
    load_env_file = env_loader
    get_llm_provider = llm_provider_getter
    get_gemini_api_key = gemini_api_key_getter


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
