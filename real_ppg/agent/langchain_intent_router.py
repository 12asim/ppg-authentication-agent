import json
import os
import re
from typing import Optional

try:
    from langchain_ollama import ChatOllama
except Exception:
    ChatOllama = None

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config


ALLOWED_ACTIONS = {
    "switch_dataset",
    "run_ppg_processing",
    "create_60_20_20_split",
    "train_pipeline",
    "validation_pipeline",
    "full_ml_workflow",
    "full_project_workflow",
    "show_summary",
    "show_report",
    "status",
    "tools",
    "unknown",
}

ALLOWED_DATASETS = {config.DATASET_ARFINA, config.DATASET_SEEING_RED, None}


def _extract_json_object(text: str) -> Optional[dict]:
    cleaned = text.strip()

    # Local LLMs sometimes return ```json ... ```
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def _normalize_dataset(dataset):
    if dataset is None:
        return None

    normalized = str(dataset).strip().lower().replace("-", "_").replace(" ", "_")

    if normalized in {config.DATASET_ARFINA, "arfina_dataset", config.DATASET_CFISHR, "cfishr_dataset"}:
        return config.DATASET_ARFINA

    if normalized in {config.DATASET_SEEING_RED, "seeingred", "seeing_red_dataset"}:
        return config.DATASET_SEEING_RED

    return None


def heuristic_route(user_request: str) -> Optional[dict]:
    request = user_request.lower().strip()
    words = set(request.replace("-", " ").replace("_", " ").replace("/", " ").split())
    compact = request.replace("-", "").replace("_", "").replace("/", "").replace(" ", "")

    dataset = None
    if config.DATASET_ARFINA in words or config.DATASET_CFISHR in words:
        dataset = config.DATASET_ARFINA
    elif "seeing" in words and "red" in words:
        dataset = config.DATASET_SEEING_RED

    if {"tool", "tools"} & words:
        return {"action": "tools", "dataset": None}

    if "status" in words:
        return {"action": "status", "dataset": dataset}

    if {"summary", "summarize"} & words:
        return {"action": "show_summary", "dataset": dataset}

    if {"report", "reports", "details"} & words:
        return {"action": "show_report", "dataset": dataset}

    if dataset and ({"switch", "change", "set", "use"} & words):
        return {"action": "switch_dataset", "dataset": dataset}

    if "602020" in compact or {"split", "splits"} & words:
        return {"action": "create_60_20_20_split", "dataset": dataset}

    if "train" in words and "validation" not in words and "validate" not in words:
        return {"action": "train_pipeline", "dataset": dataset}

    if "validation" in words or "validate" in words:
        return {"action": "validation_pipeline", "dataset": dataset}

    if "active" in words or "preprocess" in words or "processing" in words:
        return {"action": "run_ppg_processing", "dataset": dataset}

    asks_to_run = bool({"run", "do", "start", "execute"} & words)
    asks_full = bool({"full", "whole", "complete", "everything", "workflow", "pipeline"} & words)

    if asks_to_run and asks_full:
        if "raw" in words or "preprocess" in words or "processing" in words:
            return {"action": "full_project_workflow", "dataset": dataset}
        return {"action": "full_ml_workflow", "dataset": dataset}

    return None


def route_request(user_request: str, model_name: Optional[str] = None) -> Optional[dict]:
    """
    Return:
      {"action": "...", "dataset": "arfina" | "seeing_red" | None}

    This router uses LangChain + Ollama first.
    If that fails or returns invalid output, it falls back to simple heuristics.
    """

    model_name = model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

    if ChatOllama is not None:
        prompt = f"""
You are an intent router for a PPG research agent.

Return only one JSON object. No markdown. No explanation.

Allowed actions:
- switch_dataset
- run_ppg_processing
- create_60_20_20_split
- train_pipeline
- validation_pipeline
- full_ml_workflow
- full_project_workflow
- show_summary
- show_report
- status
- tools
- unknown

Allowed datasets:
- arfina
- seeing_red
- null

Definitions:
- run_ppg_processing means run-active: convert PPG files into usable feature rows.
- create_60_20_20_split means create the 60 percent train, 20 percent test, 20 percent validation split.
- train_pipeline means train models on 60 percent train and compare on 20 percent test.
- validation_pipeline means load the saved best model and evaluate on final validation data without retraining.
- full_ml_workflow means create_60_20_20_split, then train_pipeline, then validation_pipeline.
- full_project_workflow means run_ppg_processing, then create_60_20_20_split, then train_pipeline, then validation_pipeline.
- show_summary means print the short summary for a dataset.
- show_report means print the longer reports for a dataset.

User request:
{user_request!r}

Return JSON exactly like:
{{"action":"full_ml_workflow","dataset":"arfina"}}
"""

        try:
            llm = ChatOllama(model=model_name, temperature=0, format="json")
            response = llm.invoke(prompt)
            parsed = _extract_json_object(response.content)
        except Exception:
            parsed = None

        if isinstance(parsed, dict):
            action = parsed.get("action")
            dataset = _normalize_dataset(parsed.get("dataset"))

            request = user_request.lower().strip()
            words = set(request.replace("-", " ").replace("_", " ").replace("/", " ").split())
            compact = request.replace("-", "").replace("_", "").replace("/", "").replace(" ", "")

            # If the user did not explicitly mention a dataset, do not let the LLM invent one.
            mentioned_dataset = (
                "arfina" in words
                or "cfishr" in words
                or ("seeing" in words and "red" in words)
            )
            if not mentioned_dataset:
                dataset = None

            # Raw/preprocessing requests should include run-active, not only ML split/train/validate.
            if action == "full_ml_workflow" and (
                "raw" in words
                or "preprocess" in words
                or "preprocessing" in words
                or "processing" in words
                or "fromscratch" in compact
                or ("from" in words and "scratch" in words)
            ):
                action = "full_project_workflow"

            # For demo, results should default to short summary unless the user asks for full report/details.
            if action == "show_report" and not ({"report", "reports", "details", "detailed", "full"} & words):
                action = "show_summary"

            if action in ALLOWED_ACTIONS:
                if action == "unknown":
                    return heuristic_route(user_request)

                if dataset not in ALLOWED_DATASETS:
                    dataset = None

                return {"action": action, "dataset": dataset}

    return heuristic_route(user_request)


if __name__ == "__main__":
    test_requests = [
        "run the pipeline for arfina dataset",
        "do 60 20 20 for seeing red",
        "split the data into train test validation",
        "train the model",
        "validate the best model",
        "show me the seeing red results",
        "run everything from raw data for arfina",
        "switch to seeing red",
        "what tools do you have",
    ]

    for request in test_requests:
        print(request)
        print(route_request(request))
        print()
