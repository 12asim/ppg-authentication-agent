import json
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma3:1b"

TOOL_DESCRIPTIONS = {
    "inspect_data": "Check whether the raw PPG data folder exists and inspect available PPG CSV files.",
    "preprocess_data": "Run preprocessing on raw PPG signal CSV files.",
    "segment_data": "Split preprocessed PPG signals into fixed-length segments.",
    "quality_check_segments": "Check segment quality and keep only good PPG segments.",
    "extract_features": "Extract numeric features from good PPG segments.",
    "train_baseline_models": "Train and compare baseline machine-learning models.",
    "analyze_feature_importance": "Analyze which extracted features are most important.",
    "check_evaluation_protocol": "Check dataset/session limitations and evaluation protocol problems.",
    "generate_final_report": "Generate the final combined Markdown report.",
    "get_pipeline_status": "Check which pipeline steps are complete and which outputs are missing.",
    "list_expected_outputs": "List expected output files and whether each output exists.",
    "run_full_pipeline": "Run the full PPG workflow from preprocessing through reports.",
}

ALLOWED_TOOLS = list(TOOL_DESCRIPTIONS.keys())


def ask_ollama(user_request: str) -> dict:
    tool_text = "\n".join(
        f"- {name}: {description}"
        for name, description in TOOL_DESCRIPTIONS.items()
    )

    prompt = f"""
You are a strict tool selector for a PPG machine-learning pipeline.

Your job is to choose exactly ONE tool from the allowed tools.

Allowed tools:
{tool_text}

Important examples:
- "What is the current pipeline status?" -> get_pipeline_status
- "Which steps are complete?" -> get_pipeline_status
- "What outputs exist?" -> list_expected_outputs
- "Show me the output files" -> list_expected_outputs
- "Can you check if the PPG data is there?" -> inspect_data
- "Run preprocessing" -> preprocess_data
- "Split the signals into segments" -> segment_data
- "Check segment quality" -> quality_check_segments
- "Extract features" -> extract_features
- "Train the models" -> train_baseline_models
- "Generate the final report" -> generate_final_report
- "Run the whole pipeline" -> run_full_pipeline

User request:
{user_request}

Rules:
- Return only valid JSON.
- Do not use markdown.
- Do not explain.
- The tool value must be exactly one of the allowed tool names.
- Do not invent a tool name.

Return format:
{{"tool": "TOOL_NAME"}}
""".strip()

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        },
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    content = result["message"]["content"].strip()
    content = content.replace("```json", "").replace("```", "").strip()

    parsed = json.loads(content)
    tool = parsed.get("tool")

    if tool not in ALLOWED_TOOLS:
        raise ValueError(f"Invalid tool selected by local model: {tool}")

    return parsed


def main():
    print("Local Ollama Tool Selector Test")
    print("Type a request, or type 'quit' to exit.\n")

    while True:
        user_request = input("Request: ").strip()

        if user_request.lower() in {"quit", "exit"}:
            break

        try:
            result = ask_ollama(user_request)
            print(f"Selected tool: {result['tool']}\n")
        except Exception as error:
            print(f"Local model failed: {error}\n")


if __name__ == "__main__":
    main()