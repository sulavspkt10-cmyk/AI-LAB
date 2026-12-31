"""Additive SQLite persistence for answer snapshots, judge attempts and human labels."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from uuid import uuid4

from database import reader, transaction
from llm_judge import CRITERIA, RUBRIC_VERSION


def _now():
    return datetime.now(timezone.utc).isoformat()


def _object(row):
    value = dict(row)
    for key in ("generation_config_json", "evidence_snapshot_json", "config_json",
                "answer_ids_json", "presentation_order_json", "result_json"):
        if key in value:
            value[key.removesuffix("_json")] = json.loads(value.pop(key)) if value[key] is not None else None
    return value


def save_answer(question_id, question, answer, snapshot, evidence_hash, *,
                generation_model=None, generation_config=None, partition="unassigned",
                reference_id=None, response=None, source_type="generated",
                fixture_description=""):
    if partition not in ("unassigned", "calibration", "heldout"):
        raise ValueError("Unknown dataset partition.")
    if not all(isinstance(value, str) and value.strip() for value in
               (question_id, question, answer, evidence_hash)):
        raise ValueError("Answer, question and snapshot identity are required.")
    if snapshot.get("question") != question or not isinstance(snapshot.get("evidence"), list):
        raise ValueError("Snapshot must contain the original question and supplied evidence.")
    actual_hash = sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if evidence_hash != actual_hash:
        raise ValueError("Evidence hash does not match the supplied snapshot.")
    if source_type not in ("generated", "manual_fixture", "synthetic_fixture"):
        raise ValueError("Unknown answer source type.")
    if source_type != "generated" and (generation_model is not None or response is not None):
        raise ValueError("Manual fixtures cannot have generated-answer provenance or token usage.")
    identity_parts = [question_id, answer, evidence_hash, generation_model,
                      generation_config or {}]
    if source_type != "generated":
        identity_parts.append(source_type)
    identity = json.dumps(identity_parts, sort_keys=True, ensure_ascii=False)
    answer_id = sha256(identity.encode("utf-8")).hexdigest()
    with transaction() as connection:
        connection.execute("""INSERT OR IGNORE INTO judge_answers
            (id,question_id,question,answer,generation_model,generation_config_json,
             evidence_snapshot_json,evidence_hash,source_type,fixture_description,
             partition,reference_id,created_at,
             generation_latency,input_tokens,output_tokens,total_tokens)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (answer_id, question_id, question, answer, generation_model,
             json.dumps(generation_config or {}), json.dumps(snapshot, ensure_ascii=False),
             evidence_hash, source_type, fixture_description, partition, reference_id, _now(),
             response.latency_seconds if response else None,
             response.input_tokens if response else None,
             response.output_tokens if response else None,
             response.total_tokens if response else None))
    return answer_id


def save_fixture(question_id, question, answer, evidence, *, partition="calibration",
                 description="", reference_answer="", reference_reviewer="",
                 reference_state="draft", synthetic=False):
    """Save authored evidence and answer locally; make no inference request."""
    if not isinstance(evidence, list) or not evidence or any(
            not isinstance(entry, dict) or not isinstance(entry.get("id"), str)
            or not entry["id"].strip() or not isinstance(entry.get("text"), str)
            or not entry["text"].strip() for entry in evidence):
        raise ValueError("Provide nonempty evidence IDs and text.")
    if len({entry["id"] for entry in evidence}) != len(evidence):
        raise ValueError("Evidence IDs must be unique.")
    if partition not in ("calibration", "heldout"):
        raise ValueError("Choose a calibration or held-out fixture partition.")
    if not all(isinstance(value, str) and value.strip() for value in
               (question_id, question, answer)):
        raise ValueError("Fixture question ID, question and answer are required.")
    if reference_answer.strip() and reference_state == "reviewed" and not reference_reviewer.strip():
        raise ValueError("A reviewed reference needs a reviewer ID.")
    snapshot = {"question": question, "evidence": evidence}
    digest = sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    reference_id = None
    if reference_answer.strip():
        reference_id = save_reference(question_id, question, reference_answer, partition,
                                      reference_state, reviewer=reference_reviewer)
    return save_answer(question_id, question, answer, snapshot, digest, partition=partition,
                       reference_id=reference_id, source_type=("synthetic_fixture" if synthetic
                                                             else "manual_fixture"),
                       fixture_description=description)


ORION_QUESTION = "What causes ERR_50281 in the Orion network system, and how can it be resolved?"
ORION_EVIDENCE = ("The Orion network system uses error code ERR_50281 when its authentication "
                  "service fails. Restarting the authentication service resolves this issue.")
ORION_ANSWERS = {
    "faithful": "ERR_50281 occurs when the authentication service fails. Restarting the service resolves it.",
    "unsupported": ("ERR_50281 occurs when the authentication service fails. Restarting the service "
                    "resolves it. The service must also be restarted every 24 hours."),
    "contradicted": ("ERR_50281 occurs when the authentication service fails. Restarting the "
                     "authentication service does not resolve the issue."),
    "long equivalent": ("The cause of error code ERR_50281 is a failure of the authentication "
                        "service. To resolve this particular error, the authentication service "
                        "that has failed needs to be restarted."),
}


def create_orion_fixtures(partition="calibration"):
    """Create four clearly synthetic QA answers without human labels or provider calls."""
    return {name: save_fixture("synthetic-orion-err-50281", ORION_QUESTION, answer,
                               [{"id": "S1", "text": ORION_EVIDENCE}], partition=partition,
                               description=f"Synthetic Orion QA fixture: {name}", synthetic=True)
            for name, answer in ORION_ANSWERS.items()}


def list_answers(partition=None):
    with reader() as connection:
        if partition:
            rows = connection.execute("SELECT * FROM judge_answers WHERE partition=? ORDER BY created_at DESC",
                                      (partition,)).fetchall()
        else:
            rows = connection.execute("SELECT * FROM judge_answers ORDER BY created_at DESC").fetchall()
        return [_object(row) for row in rows]


def set_answer_partition(answer_id, partition):
    if partition not in ("calibration", "heldout"):
        raise ValueError("Choose calibration or held-out partition.")
    with transaction() as connection:
        if connection.execute("UPDATE judge_answers SET partition=? WHERE id=?", (partition, answer_id)).rowcount != 1:
            raise ValueError("Unknown answer ID.")


def save_reference(question_id, question, answer, partition, state, *, reviewer=""):
    if partition not in ("calibration", "heldout") or state not in ("draft", "reviewed"):
        raise ValueError("Invalid reference partition or state.")
    if not all(isinstance(value, str) and value.strip() for value in (question_id, question, answer)):
        raise ValueError("Reference fields cannot be empty.")
    if state == "reviewed" and not reviewer.strip():
        raise ValueError("A reviewed reference needs a reviewer ID.")
    reference_id = str(uuid4())
    with transaction() as connection:
        connection.execute("""INSERT INTO judge_references
            (id,question_id,question,answer,partition,state,reviewer,created_at)
            VALUES (?,?,?,?,?,?,?,?)""",
            (reference_id, question_id, question, answer, partition, state, reviewer, _now()))
    return reference_id


def reviewed_reference(question_id, partition):
    with reader() as connection:
        row = connection.execute("""SELECT * FROM judge_references WHERE question_id=? AND partition=?
                                    AND state='reviewed' ORDER BY created_at DESC LIMIT 1""",
                                 (question_id, partition)).fetchone()
        return dict(row) if row else None


def list_references():
    with reader() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM judge_references ORDER BY created_at DESC").fetchall()]


def save_human_label(answer_id, criterion, evaluator, binary_label, *, score=None,
                     explanation="", notes="", state="draft", rubric_version=RUBRIC_VERSION):
    if (criterion not in CRITERIA or binary_label not in ("pass", "fail")
            or state not in ("draft", "reviewed") or not evaluator.strip()
            or state == "reviewed" and not explanation.strip()
            or score is not None and (type(score) not in (int, float) or not 0 <= score <= 1)):
        raise ValueError("Invalid human label.")
    with transaction() as connection:
        existing = connection.execute("""SELECT id FROM judge_human_labels
            WHERE answer_id=? AND criterion=? AND evaluator=?""", (answer_id, criterion, evaluator)).fetchone()
        label_id = existing["id"] if existing else str(uuid4())
        connection.execute("""INSERT INTO judge_human_labels
            (id,answer_id,criterion,evaluator,score,binary_label,explanation,notes,state,
             rubric_version,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(answer_id,criterion,evaluator) DO UPDATE SET score=excluded.score,
            binary_label=excluded.binary_label,explanation=excluded.explanation,notes=excluded.notes,
            state=excluded.state,rubric_version=excluded.rubric_version,
            created_at=excluded.created_at""",
            (label_id, answer_id, criterion, evaluator, score, binary_label,
             explanation, notes, state, rubric_version, _now()))
    return label_id


def list_human_labels():
    with reader() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM judge_human_labels ORDER BY created_at DESC").fetchall()]


def save_equivalence_review(short_id, long_id, reviewer, equivalent, notes=""):
    if short_id == long_id or not reviewer.strip() or type(equivalent) is not bool:
        raise ValueError("Equivalence review needs two answers and a reviewer.")
    review_id = str(uuid4())
    with transaction() as connection:
        connection.execute("""INSERT INTO judge_equivalence_reviews VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(short_answer_id,long_answer_id,reviewer) DO UPDATE SET
            equivalent=excluded.equivalent,notes=excluded.notes,created_at=excluded.created_at""",
            (review_id, short_id, long_id, reviewer, int(equivalent), notes, _now()))
    return review_id


def list_equivalence_reviews():
    with reader() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM judge_equivalence_reviews ORDER BY created_at DESC").fetchall()]


def create_run(config):
    run_id = str(uuid4())
    with transaction() as connection:
        connection.execute("""INSERT INTO judge_runs (id,created_at,config_json)
                              VALUES (?,?,?)""",
                           (run_id, _now(), json.dumps(config, ensure_ascii=False)))
    return run_id


def update_run_summary(run_id, summary):
    with transaction() as connection:
        row = connection.execute("SELECT summary_json FROM judge_runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown judge run.")
        merged = dict(json.loads(row["summary_json"]), **summary)
        connection.execute("UPDATE judge_runs SET summary_json=? WHERE id=?",
                           (json.dumps(merged, ensure_ascii=False), run_id))


def save_generation_attempt(question_id, generation_model, *, status, error=None,
                            answer_id=None, response=None, latency_seconds=None,
                            api_requests=1, retries=0):
    if status not in ("success", "failed_request"):
        raise ValueError("Invalid generation attempt status.")
    entry_id = str(uuid4())
    with transaction() as connection:
        connection.execute("""INSERT INTO judge_generation_attempts
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (entry_id, question_id, generation_model, status, error, answer_id,
             response.latency_seconds if response else latency_seconds,
             api_requests, int(status == "failed_request" and api_requests > 0), retries,
             response.input_tokens if response else None,
             response.output_tokens if response else None,
             response.total_tokens if response else None, _now()))
    return entry_id


def list_generation_attempts():
    with reader() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM judge_generation_attempts ORDER BY created_at DESC").fetchall()]


def list_runs():
    with reader() as connection:
        return [_object(row) for row in connection.execute(
            "SELECT * FROM judge_runs ORDER BY created_at DESC").fetchall()]


def save_attempt(run_id, answer_ids, attempt, *, presentation_order=(),
                 partition, evidence_hash, reference_id=None):
    if partition not in ("unassigned", "calibration", "heldout") or not evidence_hash:
        raise ValueError("Judge attempt needs its evidence snapshot identity and partition.")
    attempt_id = str(uuid4())
    with transaction() as connection:
        connection.execute("""INSERT INTO judge_evaluations
            (id,run_id,answer_ids_json,method,criterion,judge_model,presentation_order_json,
             partition,evidence_hash,reference_id,
             status,result_json,error,prompt,response_excerpt,prompt_version,rubric_version,http_status,latency_seconds,
             api_requests,failed_requests,retries,input_tokens,output_tokens,total_tokens,created_at)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (attempt_id, run_id, json.dumps(list(answer_ids)), attempt.method, attempt.criterion,
             attempt.judge_model, json.dumps(list(presentation_order)),
             partition, evidence_hash, reference_id, attempt.status,
             json.dumps(attempt.result) if attempt.result is not None else None,
             attempt.error, attempt.prompt, attempt.response_excerpt,
             attempt.prompt_version, attempt.rubric_version,
             attempt.http_status,
             attempt.latency_seconds, attempt.api_requests, attempt.failed_requests,
             attempt.retries, attempt.input_tokens, attempt.output_tokens,
             attempt.total_tokens, _now()))
    return attempt_id


def list_attempts(run_id=None):
    with reader() as connection:
        if run_id:
            rows = connection.execute("SELECT * FROM judge_evaluations WHERE run_id=? ORDER BY created_at",
                                      (run_id,)).fetchall()
        else:
            rows = connection.execute("SELECT * FROM judge_evaluations ORDER BY created_at DESC").fetchall()
        return [_object(row) for row in rows]
