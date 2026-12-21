"""Two-model manual comparison using the existing inference service."""

import time

from inference import InferenceError, generate_response
from model_config import MODELS


def compare_two_models(prompt, models, *, temperature, top_p, max_output_tokens,
                       request=generate_response, pause=time.sleep, spacing_seconds=2.0):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a prompt before generating responses.")
    if len(models) != 2 or models[0] == models[1] or any(model not in MODELS for model in models):
        raise ValueError("Select two different configured models.")
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= min(
            MODELS[model]["max_completion_tokens"] for model in models):
        raise ValueError("Choose an output limit supported by both models.")
    outcomes = {}
    for index, model in enumerate(models):
        if index and spacing_seconds > 0:
            pause(spacing_seconds)
        try:
            result = request(prompt=prompt, model=model, temperature=temperature,
                             top_p=top_p, top_k=None,
                             max_output_tokens=max_output_tokens)
        except InferenceError as error:
            outcomes[model] = {"status": "failed_request", "result": None,
                               "error": str(error), "http_status": error.status_code,
                               "latency_seconds": error.latency_seconds}
            if error.status_code in (401, 403, 429):
                break
        else:
            outcomes[model] = {"status": "success", "result": result,
                               "error": None, "http_status": result.status_code,
                               "latency_seconds": result.latency_seconds}
    for model in models:
        outcomes.setdefault(model, {"status": "not_attempted", "result": None,
                                    "error": None, "http_status": None,
                                    "latency_seconds": None})
    return outcomes
