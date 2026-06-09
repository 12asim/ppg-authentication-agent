import tools

"""
agent_controller.py

Purpose:
    Simple command-line controller for the real PPG pipeline tools.

Why this exists:
    tools.py defines safe pipeline functions.
    This file lets a user type a request and have the controller call the right tool.

Important:
    This is still a basic rule-based controller.
    It is NOT the final LLM-based agent yet.

Next version:
    Replace choose_tool() with Gemini/LLM intent interpretation.
"""


def choose_tool(user_request):
    """
    Choose which tool to run based on the user's request.

    This is intentionally simple for now.
    It proves the tool architecture works before adding an LLM.
    """
    request = user_request.lower()

    if "inspect" in request or "data" in request:
        return "inspect_data", tools.inspect_data

    if "preprocess" in request or "clean" in request:
        return "preprocess_data", tools.preprocess_data

    if "segment" in request or "split" in request:
        return "segment_data", tools.segment_data

    if "quality" in request or "bad segment" in request:
        return "quality_check_segments", tools.quality_check_segments

    if "feature importance" in request or "important features" in request:
        return "analyze_feature_importance", tools.analyze_feature_importance

    if "feature" in request or "extract" in request:
        return "extract_features", tools.extract_features

    if "train" in request or "model" in request:
        return "train_baseline_models", tools.train_baseline_models

    if "protocol" in request or "evaluation" in request:
        return "check_evaluation_protocol", tools.check_evaluation_protocol

    if "final report" in request or "report" in request:
        return "generate_final_report", tools.generate_final_report

    if "full" in request or "pipeline" in request or "run everything" in request:
        return "run_full_pipeline", tools.run_full_pipeline

    if "outputs" in request or "files" in request:
        return "list_expected_outputs", tools.list_expected_outputs

    return None, None


def print_result(result):
    """
    Print tool result in a readable way.
    """
    if isinstance(result, dict):
        print("Success:", result.get("success"))

        if "message" in result:
            print("Message:", result["message"])

        if "file_count" in result:
            print("File count:", result["file_count"])

        if "first_files" in result:
            print("First files:", result["first_files"])

        if "outputs" in result:
            print("Outputs:")
            for name, info in result["outputs"].items():
                print(f"- {name}: {info['exists']} ({info['path']})")

        if "command" in result:
            print("Command:", result["command"])

        if "stdout" in result and result["stdout"]:
            print()
            print("STDOUT:")
            print(result["stdout"])

        if "stderr" in result and result["stderr"]:
            print()
            print("STDERR:")
            print(result["stderr"])

    else:
        print(result)


def main():
    print("Real PPG Agent Controller")
    print("Type a request, or type 'quit' to exit.")
    print()
    print("Examples:")
    print("- inspect data")
    print("- run preprocessing")
    print("- segment data")
    print("- run quality check")
    print("- extract features")
    print("- train models")
    print("- check protocol")
    print("- generate final report")
    print("- run full pipeline")
    print()

    while True:
        user_request = input("What should I do? ").strip()

        if user_request.lower() in {"quit", "exit"}:
            print("Bye.")
            break

        tool_name, tool_function = choose_tool(user_request)

        if tool_function is None:
            print("I do not know which tool to run for that request.")
            print("Try: inspect, preprocess, segment, quality check, extract features, train models, protocol, report, or full pipeline.")
            print()
            continue

        print()
        print(f"Selected tool: {tool_name}")
        print()

        result = tool_function()
        print_result(result)
        print()


if __name__ == "__main__":
    main()