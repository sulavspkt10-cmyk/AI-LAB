"""Sequential, bounded model benchmarking through the shared inference client."""

import time

from evaluation import (calculate_accuracy, calculate_average_latency,
                        calculate_success_rate, calculate_token_consumption,
                        evaluate_answer, validate_dataset)
from inference import InferenceError, generate_response
from model_config import MODELS


MAX_BENCHMARK_REQUESTS = 15
REQUEST_SPACING_SECONDS = 2.0
STOP_STATUS_CODES = {401, 403, 429}


def summarize_results(results):
    successful = [row for row in results if row["status"] == "success"]
    failed = [row for row in results if row["status"] == "failed_request"]
    return {
        "questions_attempted": len(successful) + len(failed),
        "successful_requests": len(successful),
        "failed_requests": len(failed),
        "correct_answers": sum(row["correct"] is True for row in successful),
        "incorrect_answers": sum(row["correct"] is False for row in successful),
        "accuracy": calculate_accuracy(results),
        "success_rate": calculate_success_rate(results),
        "average_latency_seconds": calculate_average_latency(results),
        "total_tokens": calculate_token_consumption(results),
        "token_reports": sum(row.get("total_tokens") is not None for row in successful),
        "not_attempted": sum(row["status"] == "not_attempted" for row in results),
    }


def benchmark_models(dataset, models, *, progress=None, pause=time.sleep,
                     request=generate_response, spacing_seconds=REQUEST_SPACING_SECONDS):
    """Score each model/question pair in order. Never retry or infer missing metrics."""
    questions = validate_dataset(dataset)
    if not isinstance(models, (list, tuple)) or len(models) != len(set(models)):
        raise ValueError("Select a list of distinct models.")
    if any(model not in MODELS for model in models):
        raise ValueError("Choose models from the configured Groq model list.")
    if len(questions) * len(models) > MAX_BENCHMARK_REQUESTS:
        raise ValueError(f"A benchmark is limited to {MAX_BENCHMARK_REQUESTS} requests.")

    results = []
    stop_reason = None
    pairs = [(model, question) for model in models for question in questions]
    for index, (model, question) in enumerate(pairs):
        row = {
            "model": model, "question_id": question["id"],
            "category": question["category"], "prompt": question["prompt"],
            "expected_answer": question["expected_answer"],
            "evaluation_method": question["evaluation_method"],
            "status": "not_attempted", "generated_answer": None, "correct": None,
            "error": None, "http_status": None, "latency_seconds": None,
            "input_tokens": None, "output_tokens": None, "total_tokens": None,
        }
        if stop_reason is None:
            try:
                response = request(
                    prompt=question["prompt"], model=model,
                    temperature=0.0, top_p=1.0, top_k=None,
                    max_output_tokens=64,
                )
            except InferenceError as error:
                row.update(status="failed_request", error=str(error),
                           http_status=error.status_code,
                           latency_seconds=error.latency_seconds)
                if error.status_code in STOP_STATUS_CODES:
                    stop_reason = str(error)
            else:
                row.update(status="success", generated_answer=response.answer,
                           correct=evaluate_answer(response.answer, question["expected_answer"],
                                                   question["evaluation_method"]),
                           http_status=response.status_code,
                           latency_seconds=response.latency_seconds,
                           input_tokens=response.input_tokens,
                           output_tokens=response.output_tokens,
                           total_tokens=response.total_tokens)
        results.append(row)
        if progress is not None:
            progress(index + 1, len(pairs))
        if stop_reason is None and index < len(pairs) - 1 and spacing_seconds > 0:
            pause(spacing_seconds)

    return {
        "results": results,
        "summary": summarize_results(results),
        "by_model": {model: summarize_results([r for r in results if r["model"] == model])
                     for model in models},
        "stop_reason": stop_reason,
        "parameters": {"temperature": 0.0, "top_p": 1.0,
                       "max_output_tokens": 64},
    }
