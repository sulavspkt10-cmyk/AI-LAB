"""Standalone Groq command-line test for the reusable inference module."""

import json

from inference import DEFAULT_MODEL, InferenceError, generate_response


PROMPT = "Explain gravity in two sentences."
MAX_TOKENS = 64


def main():
    """Send one small request through the shared inference function."""

    try:
        result = generate_response(
            prompt=PROMPT,
            model=DEFAULT_MODEL,
            temperature=0.2,
            top_p=0.95,
            top_k=None,
            max_output_tokens=MAX_TOKENS,
        )
    except InferenceError as error:
        print(f"Inference failed: {error}")
        if error.status_code is not None:
            print(f"HTTP status code: {error.status_code}")
        return

    print(f"HTTP status code: {result.status_code}")
    print(f"Inference latency: {result.latency_seconds:.2f} seconds")
    print("Request JSON:")
    print(json.dumps(result.request_payload, indent=2))
    print("Raw JSON response:")
    print(json.dumps(result.raw_response, indent=2))
    print("AI-generated answer:")
    print(result.answer)
    print("Token usage:")
    print(
        json.dumps(
            {
                "prompt_tokens": result.input_tokens,
                "completion_tokens": result.output_tokens,
                "total_tokens": result.total_tokens,
            },
            indent=2,
        )
    )
    print("Finish reason:", result.finish_reason or "Unavailable")


if __name__ == "__main__":
    main()
