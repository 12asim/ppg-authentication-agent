from pathlib import Path
import json
import os
import re

try:
    from google import genai
except ImportError:
    genai = None

try:
    from real_ppg import tools
except ModuleNotFoundError:
    import tools


"""
llm_agent_controller.py

Purpose:
    LLM-based controller for the real PPG pipeline tools.

Main idea:
    User request
    -> Gemini interprets what the user wants
    -> Gemini selects ONE safe predefined tool
    -> Python validates the tool name
    -> Python runs that tool from tools.py

Important:
    The LLM does NOT run arbitrary code.
    The LLM only chooses from tools that already exist in tools.py.

Fallback:
    If Gemini fails because of API overload, missing key, internet issue, etc.,
    the program does NOT use keyword guessing.
    It asks the user to manually choose a tool from a numbered menu.

Why this matters:
    This avoids going back to weak keyword-based agent logic.
"""


PROJECT_ROOT = Path(__file__).resolve().parent.parent


AVAILABLE_TOOLS = {
    "inspect_data": {
        "function": tools.inspect_data,
        "description": "Check whether the private PPG data folder exists and count PPG CSV files.",
    },
    "preprocess_data": {
        "function": tools.preprocess_data,
        "description": "Preprocess all raw PPG CSV files and create cleaned PPG outputs.",
    },
    "segment_data": {
        "function": tools.segment_data,
        "description": "Split preprocessed PPG signals into fixed-length segments.",
    },
    "quality_check_segments": {
        "function": tools.quality_check_segments,
        "description": "Run quality checks on PPG segments and copy good segments.",
    },
    "extract_features": {
        "function": tools.extract_features,
        "description": "Extract baseline statistical, peak, and frequency features from good PPG segments.",
    },
    "train_baseline_models": {
        "function": tools.train_baseline_models,
        "description": "Train and compare baseline ML models on extracted PPG features.",
    },
    "check_evaluation_protocol": {
        "function": tools.check_evaluation_protocol,
        "description": "Check whether the current evaluation protocol is trustworthy or only a sanity check.",
    },
    "analyze_feature_importance": {
        "function": tools.analyze_feature_importance,
        "description": "Run Random Forest feature importance analysis.",
    },
    "generate_final_report": {
        "function": tools.generate_final_report,
        "description": "Generate one combined final Markdown report from pipeline outputs.",
    },
    "run_full_pipeline": {
        "function": tools.run_full_pipeline,
        "description": "Run the full PPG pipeline end-to-end.",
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


def load_env_file():
    """
    Load simple KEY=VALUE entries from .env.

    This lets the script read GEMINI_API_KEY without requiring python-dotenv.
    """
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


def get_api_key():
    """
    Get Gemini API key from environment or .env file.
    """
    load_env_file()

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Missing Gemini API key. Add GEMINI_API_KEY=your_key_here to .env"
        )

    return api_key


def build_tool_selection_prompt(user_request):
    """
    Build the prompt sent to Gemini.

    We give Gemini:
        - the user request
        - the list of allowed tools
        - strict JSON output rules

    Gemini must return one tool name.
    """
    tool_lines = []

    for tool_name, tool_info in AVAILABLE_TOOLS.items():
        tool_lines.append(f"- {tool_name}: {tool_info['description']}")

    tool_list = "\n".join(tool_lines)

    return f"""
You are an intent selector for a PPG research machine-learning pipeline.

Your job:
Choose exactly one tool that best matches the user's request.

Available tools:
{tool_list}

Rules:
- Return only valid JSON.
- Do not include Markdown.
- Do not explain outside the JSON.
- The tool_name must be one of the available tool names exactly.
- If the request asks for multiple actions, choose the first most important action.
- If the user asks what is done, what is complete, what exists, or pipeline progress, choose get_pipeline_status.
- If the user asks what to do next, next step, recommendation, or workflow advice, choose recommend_next_step.
- If the user request is unclear, use "unknown".

JSON format:
{{
  "tool_name": "name_of_tool_or_unknown",
  "reason": "short reason"
}}

User request:
{user_request}
""".strip()


def extract_json(text):
    """
    Extract JSON from Gemini response.

    Ideally Gemini returns pure JSON.
    This function also handles cases where Gemini adds extra text.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError(f"Could not find JSON in response: {text}")

    return json.loads(match.group(0))


def choose_tool_with_llm(user_request):
    """
    Ask Gemini to select the best tool.

    Returns:
        tool_name, reason
    """
    if genai is None:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install -U google-genai"
        )

    api_key = get_api_key()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

    client = genai.Client(api_key=api_key)

    prompt = build_tool_selection_prompt(user_request)

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )

    parsed = extract_json(response.text)

    tool_name = parsed.get("tool_name", "unknown")
    reason = parsed.get("reason", "")

    if tool_name not in AVAILABLE_TOOLS:
        return "unknown", reason

    return tool_name, reason


def choose_tool_manual_fallback():
    """
    Manual fallback when Gemini fails.

    This is NOT keyword matching.
    The user explicitly chooses the tool from a numbered list.

    Why:
        If the LLM API is down or overloaded, the pipeline should still be usable.
        But we do not want to pretend keyword matching is an intelligent agent.
    """
    tool_names = list(AVAILABLE_TOOLS.keys())

    print()
    print("LLM failed. Choose a tool manually:")
    print()

    for index, tool_name in enumerate(tool_names, start=1):
        description = AVAILABLE_TOOLS[tool_name]["description"]
        print(f"{index}. {tool_name} - {description}")

    print()

    while True:
        choice = input("Enter tool number, or 'cancel': ").strip()

        if choice.lower() in {"cancel", "quit", "exit"}:
            return "unknown", "User cancelled manual fallback."

        if choice.isdigit():
            index = int(choice)

            if 1 <= index <= len(tool_names):
                tool_name = tool_names[index - 1]
                return tool_name, "Manual fallback selection."

        print("Invalid choice. Try again.")


def print_result(result):
    """
    Print tool output in a readable format.

    Different tools return different dictionaries.
    This function checks which fields exist and prints them cleanly.
    """
    if not isinstance(result, dict):
        print(result)
        return

    print("Success:", result.get("success"))

    if "message" in result:
        print("Message:", result["message"])

    if "data_available" in result:
        print("Data available:", result["data_available"])

    if "file_count" in result:
        print("File count:", result["file_count"])

    if "first_files" in result:
        print("First files:", result["first_files"])

    if "completed_steps" in result:
        print("Completed steps:")
        if result["completed_steps"]:
            for step in result["completed_steps"]:
                print(f"- {step}")
        else:
            print("- none")

    if "missing_steps" in result:
        print("Missing steps:")
        if result["missing_steps"]:
            for step in result["missing_steps"]:
                print(f"- {step}")
        else:
            print("- none")

    if "recommendation" in result:
        print("Recommendation:", result["recommendation"])

    if "outputs" in result:
        print("Outputs:")
        for name, info in result["outputs"].items():
            print(f"- {name}: {info['exists']} ({info['path']})")

    if "command" in result:
        print("Command:", result["command"])

    if result.get("stdout"):
        print()
        print("STDOUT:")
        print(result["stdout"])

    if result.get("stderr"):
        print()
        print("STDERR:")
        print(result["stderr"])


def main():
    print("Real PPG LLM Agent Controller")
    print("Type a request, or type 'quit' to exit.")
    print()
    print("Examples:")
    print("- Can you check if the PPG data is there?")
    print("- Run preprocessing on the dataset.")
    print("- Split the signals into segments.")
    print("- Check the segment quality.")
    print("- Extract features from the good segments.")
    print("- Train the baseline models.")
    print("- Which output files exist?")
    print("- What is the current pipeline status?")
    print("- What should I do next?")
    print("- Generate the final report.")
    print("- Run the whole pipeline.")
    print()

    while True:
        user_request = input("What should I do? ").strip()

        if user_request.lower() in {"quit", "exit"}:
            print("Bye.")
            break

        try:
            tool_name, reason = choose_tool_with_llm(user_request)
            selector_used = "LLM"
        except Exception as error:
            print("LLM tool selection failed:", error)
            tool_name, reason = choose_tool_manual_fallback()
            selector_used = "manual fallback"

        if tool_name == "unknown":
            print("No tool was selected.")
            print("Reason:", reason)
            print()
            continue

        print()
        print(f"{selector_used} selected tool:", tool_name)
        print("Reason:", reason)
        print()

        tool_function = AVAILABLE_TOOLS[tool_name]["function"]
        result = tool_function()

        print_result(result)
        print()


if __name__ == "__main__":
    main()