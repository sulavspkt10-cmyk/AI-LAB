"""Dataset validation and deterministic scoring for benchmark responses."""

import json
import re
import unicodedata
from pathlib import Path


EVALUATION_METHODS = {"exact_match", "normalized_exact_match"}
MANUAL_CRITERIA = (
    "Accuracy", "Relevance", "Coherence", "Instruction following",
    "Completeness", "Creativity",
)


def validate_dataset(dataset):
    """Return validated questions; reject ambiguous records before any API call."""
    if not isinstance(dataset, list):
        raise ValueError("An evaluation dataset must be a JSON list.")
    seen = set()
    for index, question in enumerate(dataset, 1):
        if not isinstance(question, dict):
            raise ValueError(f"Question {index} must be an object.")
        for field in ("id", "category", "prompt", "expected_answer", "evaluation_method"):
            if not isinstance(question.get(field), str) or not question[field].strip():
                raise ValueError(f"Question {index} needs a nonempty {field}.")
        if question["id"] in seen:
            raise ValueError(f"Duplicate question ID: {question['id']}")
        seen.add(question["id"])
        if question["evaluation_method"] not in EVALUATION_METHODS:
            raise ValueError(f"Unsupported evaluation method in question {question['id']}.")
    return dataset


def load_dataset(path):
    """Load a UTF-8 JSON dataset and validate its required fields."""
    with Path(path).open(encoding="utf-8") as source:
        return validate_dataset(json.load(source))


def normalize_text(value):
    """Ignore case, surrounding punctuation, and repeated whitespace."""
    if not isinstance(value, str):
        return None
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    value = re.sub(r"\s+", " ", value)
    return value.strip(" \t\n\r.,!?;:'\"`")


def exact_match(answer, expected):
    return isinstance(answer, str) and isinstance(expected, str) and answer == expected


def normalized_exact_match(answer, expected):
    left, right = normalize_text(answer), normalize_text(expected)
    return left is not None and right is not None and left == right


def evaluate_answer(answer, expected, method):
    """Return None when there is no response or ground truth to score."""
    if answer is None or expected is None:
        return None
    if method == "exact_match":
        return exact_match(answer, expected)
    if method == "normalized_exact_match":
        return normalized_exact_match(answer, expected)
    raise ValueError(f"Unsupported evaluation method: {method}")


def calculate_accuracy(results):
    """Correct answers divided by successfully scored responses."""
    scored = [row["correct"] for row in results if row.get("correct") is not None]
    return sum(scored) / len(scored) if scored else None


def calculate_success_rate(results):
    """Successful requests divided by attempted requests; skip unattempted rows."""
    attempted = [row for row in results if row.get("status") != "not_attempted"]
    return (sum(row.get("status") == "success" for row in attempted) / len(attempted)
            if attempted else None)


def calculate_average_latency(results):
    """Average latency for successful requests with reported latency."""
    values = [row["latency_seconds"] for row in results
              if row.get("status") == "success" and row.get("latency_seconds") is not None]
    return sum(values) / len(values) if values else None


def calculate_token_consumption(results):
    """Return a total only when every successful request reports token usage."""
    successful = [row for row in results if row.get("status") == "success"]
    if not successful or any(row.get("total_tokens") is None for row in successful):
        return None
    return sum(row["total_tokens"] for row in successful)


def score_manual(ratings, selected_criteria, weights=None):
    """Score 1–5 ratings as a percentage, with optional percentage weights.

    Returns a total and each criterion's contribution in percentage points.
    Raises ValueError for incomplete or invalid evaluations.
    """
    criteria = list(selected_criteria)
    if not criteria or len(criteria) != len(set(criteria)):
        raise ValueError("Select at least one distinct criterion.")
    if any(name not in MANUAL_CRITERIA for name in criteria):
        raise ValueError("An unknown evaluation criterion was selected.")
    if any(type(ratings.get(name)) is not int or not 1 <= ratings[name] <= 5
           for name in criteria):
        raise ValueError("Rate every selected criterion from 1 to 5.")
    if weights is None:
        shares = {name: 100 / len(criteria) for name in criteria}
        mode = "unweighted"
    else:
        if set(weights) != set(criteria):
            raise ValueError("Give each selected criterion one weight.")
        if any(type(weights[name]) not in (int, float) or not 0 <= weights[name] <= 100
               for name in criteria):
            raise ValueError("Weights must be percentages from 0 to 100.")
        if abs(sum(weights.values()) - 100) > 1e-6:
            raise ValueError("The selected weights must total 100%.")
        shares = {name: float(weights[name]) for name in criteria}
        mode = "weighted"
    contributions = {name: ratings[name] / 5 * shares[name] for name in criteria}
    return {"mode": mode, "percentage": sum(contributions.values()),
            "contributions": contributions, "weights": shares}
