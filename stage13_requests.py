"""Request previews built from submitted, immutable evaluation configurations."""

from hashlib import sha256
import json


def judge_plan(specs, answers, reference_lookup, *, method, presentation_orders):
    """Count provider calls, excluding factual checks without a reviewed reference."""
    if not specs:
        raise ValueError("Select at least one evaluation.")
    question_ids = {answers[ids[0]]["question_id"] for ids, _, _ in specs}
    unavailable = sum(criterion == "factual_correctness" and not reference_lookup(
        answers[ids[0]]["question_id"], answers[ids[0]]["partition"])
        for ids, criterion, _ in specs)
    judge_count = len(specs)-unavailable
    generation_models = sorted({answers[key]["generation_model"] for ids, _, _ in specs
                                for key in ids if answers[key]["generation_model"]})
    return dict(planned_generation_requests=0, planned_judge_requests=judge_count,
                planned_total_requests=judge_count, skipped_missing_reference=unavailable,
                question_count=len(question_ids), method=method,
                presentation_orders=presentation_orders,
                judge_models=sorted({model for _, _, model in specs}),
                generation_models=generation_models)


def generation_plan(model):
    return dict(planned_generation_requests=1, planned_judge_requests=0,
                planned_total_requests=1, question_count=1, method="generation",
                presentation_orders=0, generation_models=[model], judge_models=[])


def submitted_preview(kind, payload, plan):
    """Fingerprint the exact submitted values; subsequent unsent widget edits have no effect."""
    data = dict(kind=kind, payload=payload, plan=plan)
    data["fingerprint"] = sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return data


def actual_counts(attempts):
    """Separate transport success from application-level evaluation validity."""
    return dict(actual_judge_requests=sum(a.api_requests for a in attempts),
                actual_failed_requests=sum(a.failed_requests for a in attempts),
                successful_provider_responses=sum(bool(a.api_requests and a.http_status is not None
                                                       and 200 <= a.http_status < 300) for a in attempts),
                provider_failures=sum(bool(a.api_requests and a.status == "failed_request")
                                      for a in attempts),
                valid_evaluations=sum(a.status == "success" for a in attempts),
                invalid_evaluations=sum(a.status == "invalid_response" for a in attempts),
                retries=sum(a.retries for a in attempts))
