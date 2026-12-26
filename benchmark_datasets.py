"""Versioned local evaluation fixtures and structural label checks."""
import json
from pathlib import Path

DATASETS = {"aldermere": ("Original benchmark", "rag_v1", "Aldermere v1"),
            "hard_negative": ("Hard-negative benchmark", "hard_negative_v1", "Northbridge-Cobalt v1")}


def validate_dataset(passages, questions):
    """Reject unknown, overlapping or unsupported source annotations."""
    if not passages or not questions or any(not isinstance(v, str) or not v.strip() for v in passages.values()):
        raise ValueError("A dataset needs nonempty passages and questions.")
    if any(not isinstance(key, str) or not key for key in passages):
        raise ValueError("Passage identifiers must be nonempty strings.")
    seen = set()
    for q in questions:
        required = {"id", "question", "answerable", "expected_answer", "relevant_passages",
                    "hard_negative_passages", "category", "difficulty", "evidence", "hard_negative_reason"}
        if (not isinstance(q, dict) or not required.issubset(q)
                or any(not isinstance(q[k], str) or not q[k].strip()
                       for k in ("id", "question", "category", "difficulty"))
                or not isinstance(q["hard_negative_reason"], str)
                or not isinstance(q["evidence"], dict)):
            raise ValueError("Invalid question field types.")
        if q["id"] in seen:
            raise ValueError("Missing question fields or duplicate question ID.")
        seen.add(q["id"])
        if (type(q["answerable"]) is not bool or not q["question"].strip()
                or not q["category"].strip() or q["difficulty"] not in ("easy", "medium", "hard")):
            raise ValueError("Invalid question schema.")
        relevant, negatives = q["relevant_passages"], q["hard_negative_passages"]
        if (not isinstance(relevant, list) or not isinstance(negatives, list)
                or any(not isinstance(key, str) for key in relevant + negatives)
                or len(set(relevant)) != len(relevant) or len(set(negatives)) != len(negatives)
                or set(relevant) & set(negatives) or not set(relevant + negatives).issubset(passages)):
            raise ValueError("Invalid passage labels.")
        if (bool(relevant) != q["answerable"]
                or bool(q["expected_answer"]) != q["answerable"]
                or (q["answerable"] and not isinstance(q["expected_answer"], str))
                or (not q["answerable"] and q["expected_answer"] is not None)):
            raise ValueError("Answerability and ground truth disagree.")
        if set(q["evidence"]) != set(relevant):
            raise ValueError("Each relevant source needs a supporting excerpt.")
        for key, quote in q["evidence"].items():
            if not isinstance(quote, str) or not quote or quote not in passages[key]:
                raise ValueError("Supporting excerpt does not occur in its source.")
        if negatives and not q["hard_negative_reason"].strip():
            raise ValueError("Explain why the distractors do not answer the question.")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_dataset(key="aldermere"):
    """Keep the original fixture files intact and normalize legacy labels in memory."""
    if key not in DATASETS:
        raise ValueError("Unknown benchmark dataset.")
    _, folder, _ = DATASETS[key]
    root = Path(__file__).resolve().parent / "datasets" / folder
    passages = json.loads((root / "passages.json").read_text(encoding="utf8"), object_pairs_hook=_unique_object)
    questions = json.loads((root / "questions.json").read_text(encoding="utf8"), object_pairs_hook=_unique_object)
    if key == "aldermere":
        questions = [dict(q, answerable=bool(q["relevant_passages"]), hard_negative_passages=[],
                          category="original", difficulty="easy",
                          evidence={p: passages[p] for p in q["relevant_passages"]},
                          hard_negative_reason="") for q in questions]
    validate_dataset(passages, questions)
    return passages, questions
