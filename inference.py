"""Reusable Groq chat-completion functionality for AI Lab."""

from dataclasses import dataclass
from typing import Any
import json
import os
import time

import requests

from model_config import DEFAULT_MODEL, MODELS


API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_TIMEOUT_SECONDS = 30


@dataclass
class InferenceResult:
    """The useful pieces returned by a successful inference request."""

    model: str
    request_payload: dict[str, Any]
    raw_response: dict[str, Any]
    answer: str
    status_code: int
    latency_seconds: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None


class InferenceError(Exception):
    """A user-facing inference failure with optional response details."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        raw_response: Any = None,
        latency_seconds: float | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.raw_response = raw_response
        self.latency_seconds = latency_seconds


class UnsupportedParameterError(InferenceError):
    """Raised when a caller tries to send an unsupported model parameter."""


def _status_message(status_code: int) -> str:
    """Turn common HTTP failures into beginner-friendly explanations."""

    messages = {
        400: "The API rejected the request. Check the model name and parameters.",
        401: "Groq authentication failed. Check that GROQ_API_KEY is valid.",
        402: "Groq rejected the request because of an account or billing restriction. No paid service was enabled.",
        403: "Groq access was forbidden. Check API key permissions and account access.",
        404: "The selected model or endpoint was not found.",
        422: "The API rejected one or more request parameters.",
        429: "Groq's rate limit was reached. Wait and try again later.",
        498: "Groq could not process the request because capacity was unavailable. Try again later.",
    }

    if status_code >= 500:
        return "The inference provider is temporarily unavailable. Try again later."
    return messages.get(status_code, "The inference request failed.")


def _error_detail(response_data: Any) -> str | None:
    """Extract a safe provider error detail when one is available."""

    if not isinstance(response_data, dict):
        return None

    detail = response_data.get("error")
    if isinstance(detail, dict):
        return detail.get("message") or detail.get("detail")
    if detail:
        return str(detail)
    return None


def _token_count(usage: dict, name: str) -> int | None:
    count = usage.get(name)
    return count if type(count) is int and count >= 0 else None


def generate_response(
    prompt: str,
    model: str,
    temperature: float,
    top_p: float,
    top_k: int | None,
    max_output_tokens: int,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    *,
    system_prompt: str | None = None,
    response_format: dict[str, str] | None = None,
) -> InferenceResult:
    """Generate one response using Groq's OpenAI-compatible chat API.

    The selected model supports temperature, top_p, and
    max_completion_tokens. It does not advertise top_k, so a non-None top_k
    is rejected instead of being silently ignored.
    """

    if not prompt.strip():
        raise InferenceError("Please enter a prompt before generating a response.")

    if model not in MODELS:
        raise InferenceError("Choose a model from the verified Groq Free Plan list.")

    limit = MODELS[model]["max_completion_tokens"]
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= limit:
        raise UnsupportedParameterError(f"Maximum output tokens must be between 1 and {limit:,}.")
    if not 0 <= temperature <= 2 or not 0 <= top_p <= 1:
        raise UnsupportedParameterError("Temperature must be in [0, 2] and Top-P in [0, 1].")

    if top_k is not None:
        raise UnsupportedParameterError(
            "Top-K is not supported by the selected Groq chat route."
        )
    if response_format is not None and response_format != {"type": "json_object"}:
        raise UnsupportedParameterError("Only JSON object response format is supported.")

    token = os.getenv("GROQ_API_KEY")
    if not token:
        raise InferenceError("GROQ_API_KEY is not set. No request was sent.")
    if token in prompt or (system_prompt and token in system_prompt):
        raise InferenceError("Remove the API credential from the prompt before submitting.")

    messages = [{"role": "user", "content": prompt.strip()}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    request_payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_completion_tokens": max_output_tokens,
        "stream": False,
    }
    if response_format is not None:
        request_payload["response_format"] = response_format
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    start_time = time.perf_counter()

    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=request_payload,
            timeout=timeout_seconds,
        )
    except requests.exceptions.Timeout as error:
        latency = time.perf_counter() - start_time
        raise InferenceError(
            f"The request timed out after {latency:.2f} seconds.",
            latency_seconds=latency,
        ) from error
    except requests.exceptions.ConnectionError as error:
        latency = time.perf_counter() - start_time
        raise InferenceError(
            "The network connection failed. Check your internet connection.",
            latency_seconds=latency,
        ) from error
    except requests.exceptions.RequestException as error:
        latency = time.perf_counter() - start_time
        raise InferenceError(
            "The HTTP request failed. Check your connection and request settings.",
            latency_seconds=latency,
        ) from error

    latency = time.perf_counter() - start_time

    # Provider diagnostics can echo credentials. Redact before displaying or storing.
    response_text = response.text.replace(token, "[REDACTED]")
    try:
        response_data = json.loads(response_text)
    except ValueError as error:
        raise InferenceError(
            "The API returned a response that was not valid JSON.",
            status_code=response.status_code,
            raw_response=response_text,
            latency_seconds=latency,
        ) from error

    if not response.ok:
        detail = _error_detail(response_data)
        message = _status_message(response.status_code)
        if detail:
            message = f"{message} Provider detail: {detail}"
        raise InferenceError(
            message,
            status_code=response.status_code,
            raw_response=response_data,
            latency_seconds=latency,
        )

    choices = response_data.get("choices") if isinstance(response_data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise InferenceError(
            "The API response did not contain any choices.",
            status_code=response.status_code,
            raw_response=response_data,
            latency_seconds=latency,
        )

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise InferenceError(
            "The API response contained an unexpected choice format.",
            status_code=response.status_code,
            raw_response=response_data,
            latency_seconds=latency,
        )

    message = first_choice.get("message", {})
    answer = message.get("content") if isinstance(message, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        raise InferenceError(
            "The API response did not contain generated text.",
            status_code=response.status_code,
            raw_response=response_data,
            latency_seconds=latency,
        )

    usage = response_data.get("usage", {})
    usage = usage if isinstance(usage, dict) else {}

    return InferenceResult(
        model=model,
        request_payload=request_payload,
        raw_response=response_data,
        answer=answer.strip(),
        status_code=response.status_code,
        latency_seconds=latency,
        input_tokens=_token_count(usage, "prompt_tokens"),
        output_tokens=_token_count(usage, "completion_tokens"),
        total_tokens=_token_count(usage, "total_tokens"),
        finish_reason=first_choice.get("finish_reason"),
    )
