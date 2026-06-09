import json
import re

from dotenv import load_dotenv
from google import genai

from simple_pipeline_agent import run_pipeline, show_results, show_report, predict_students


load_dotenv()

client = genai.Client()

tools = {
    "run_pipeline": run_pipeline,
    "show_results": show_results,
    "show_report": show_report,
    "predict_students": predict_students,
}


def clean_json(text):
    text = text.strip()
    text = re.sub(r"^```json", "", text)
    text = re.sub(r"^```", "", text)
    text = re.sub(r"```$", "", text)
    return text.strip()


def choose_tool_with_gemini(user_input):
    prompt = f'''
You are a tool chooser for a small machine learning agent.

Choose exactly one tool from this list:

run_pipeline:
Use this when the user wants to train, run, test, or rebuild the ML pipeline.

show_results:
Use this when the user asks about accuracy, score, performance, results, or confusion matrix.

show_report:
Use this when the user asks to show, read, summarize, or explain the saved report.

predict_students:
Use this when the user wants to predict pass/fail for new sample students.

unknown:
Use this when the request does not match any available tool.

User request:
{user_input}

Return only JSON in this exact format:
{{"tool": "tool_name", "reason": "short reason"}}
'''

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    text = clean_json(response.text)
    return json.loads(text)


def agent_loop():
    print("Gemini LLM tool chooser")
    print("try: train the model, how good did it do, show report, predict students, quit")

    while True:
        user_input = input("\nwhat should i do? ").strip()

        if user_input.lower() in ["quit", "exit"]:
            print("bye")
            break

        try:
            choice = choose_tool_with_gemini(user_input)

        except Exception as error:
            print("Gemini tool choice failed:")
            print(error)
            continue

        tool_name = choice.get("tool")
        reason = choice.get("reason")

        print("chosen tool:", tool_name)
        print("reason:", reason)

        if tool_name == "unknown" or tool_name not in tools:
            print("i do not know which tool to use.")
            continue

        tools[tool_name]()


if __name__ == "__main__":
    agent_loop()
