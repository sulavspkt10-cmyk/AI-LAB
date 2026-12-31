"""Advanced RAG evaluation studio. All provider requests require a button click."""

from hashlib import sha256
import json
from types import SimpleNamespace

import streamlit as st

from inference import InferenceError, generate_response
from judge_benchmark import (pair_orders, position_summary, reliability_summary,
                             self_preference_summary, verbosity_summary)
from llm_judge import (CRITERIA, JSON_OBJECT_MODELS, PROMPT_VERSION, RUBRIC_VERSION,
                       evidence_snapshot, judge, unique_pairs)
from meta_evaluation import binary_from_score, compare_saved, inter_judge_agreement
from model_config import DEFAULT_MODEL, MODELS
from rag import SYSTEM_PROMPT
from stage13_store import (create_orion_fixtures, create_run, list_answers, list_attempts, list_equivalence_reviews,
                           list_generation_attempts, list_human_labels, list_references,
                           list_runs, reviewed_reference, save_answer, save_attempt,
                           save_equivalence_review, save_generation_attempt,
                           save_fixture, save_human_label, save_reference, set_answer_partition,
                           update_run_summary)
from stage13_requests import actual_counts, generation_plan, judge_plan, submitted_preview


st.title("Advanced Evaluation Studio")
st.caption("Saved evidence snapshots and reviewed labels are used for local comparisons. "
           "Provider requests occur only when a live run button is clicked.")
if st.session_state.get("stage13_notice"):
    st.success(st.session_state.pop("stage13_notice"))
answers = list_answers()
by_id = {row["id"]: row for row in answers}
models = list(MODELS)


def label(answer_id):
    row = by_id[answer_id]
    provenance = (row['generation_model'] if row.get('source_type', 'generated') == 'generated'
                  else row['source_type'].replace('_', ' '))
    return f"{row['question_id'][:10]} · {answer_id[:10]} · {provenance or 'unrecorded model'}"


def same_snapshot(ids):
    selected = [by_id[key] for key in ids]
    if len({(row["question_id"], row["evidence_hash"], row["partition"]) for row in selected}) != 1:
        raise ValueError("Compare answers with the same question, evidence snapshot and partition.")
    return selected[0]


def queue_preview(kind, payload, plan):
    st.session_state["stage13_pending"] = submitted_preview(kind, payload, plan)


def confirm_preview(kind):
    pending = st.session_state.get("stage13_pending")
    if pending is None or pending["kind"] != kind:
        return None
    if kind != "generation":
        current_plan = judge_plan(pending["payload"]["specs"], by_id, reviewed_reference,
                                  method=pending["payload"]["config"]["method"],
                                  presentation_orders=pending["plan"]["presentation_orders"])
        if current_plan != pending["plan"]:
            st.session_state.pop("stage13_pending", None)
            st.warning("Saved answers or reviewed references changed. Resubmit the form for a current request preview.")
            return None
    st.info("This is the last submitted configuration. Resubmit the form to change it. "
            "No provider request has been sent yet.")
    st.json(dict(pending["plan"], configuration_id=pending["fingerprint"][:12]))
    if st.button("Confirm live " + kind + " requests", key="confirm_" + kind):
        st.session_state.pop("stage13_pending", None)
        return pending["payload"]
    return None


def execute(specs, config):
    """Persist every attempt, stop on a rate limit, and never retry automatically."""
    config = dict(config, judge_settings={model: dict(temperature=0, top_p=1,
                       max_output_tokens=min(2048, MODELS[model]["max_completion_tokens"]),
                       response_format=({"type": "json_object"}
                                        if model in JSON_OBJECT_MODELS else None))
                       for _, _, model in specs})
    run_id = create_run(config)
    completed = []
    for ids, criterion, judge_model in specs:
        first = same_snapshot(ids)
        reference = reviewed_reference(first["question_id"], first["partition"])
        attempt = judge(config["method"], criterion, first["question"],
                        {key: by_id[key]["answer"] for key in ids},
                        first["evidence_snapshot"]["evidence"],
                        judge_model=judge_model,
                        reference=reference["answer"] if reference else None,
                        reference_reviewed=bool(reference),
                        presentation_order=ids if config["method"] == "pairwise" else None,
                        allow_ties=config.get("allow_ties", True))
        save_attempt(run_id, ids, attempt, presentation_order=ids,
                     partition=first["partition"], evidence_hash=first["evidence_hash"],
                     reference_id=reference["id"] if reference else None)
        completed.append(attempt)
        if attempt.status != "success":
            st.warning(f"{criterion}: {attempt.status}. {attempt.error or 'Inspect saved diagnostics.'}")
        if attempt.status == "failed_request" and (
                "rate limit" in (attempt.error or "").lower() or "429" in (attempt.error or "")):
            st.warning("Rate limit reached. Remaining planned requests were not sent.")
            break
    st.session_state["stage13_last_run"] = run_id
    update_run_summary(run_id, dict(**actual_counts(completed),
                                    planned_judge_requests=config.get("planned_judge_requests", len(specs)),
                                    provider_input_tokens=(sum(a.input_tokens for a in completed)
                                                           if completed and all(a.input_tokens is not None
                                                                                for a in completed) else None),
                                    provider_output_tokens=(sum(a.output_tokens for a in completed)
                                                            if completed and all(a.output_tokens is not None
                                                                                 for a in completed) else None)))
    st.write(f"Saved run {run_id[:12]}: {sum(a.api_requests for a in completed)} actual requests, "
             f"{sum(a.status == 'success' for a in completed)} valid evaluations, "
             f"{sum(a.status == 'invalid_response' for a in completed)} invalid evaluations, "
             f"{sum(a.failed_requests for a in completed)} provider failures, "
             f"{sum(a.retries for a in completed)} retries.")
    return run_id


with st.expander("Custom Evaluation Fixtures · no API requests"):
    st.caption("Manually authored answers and synthetic examples are marked as fixtures. "
               "They have no generation model or generation token usage. Human labels are never created automatically.")
    with st.form("stage13_fixture"):
        fixture_qid = st.text_input("Fixture question identifier")
        fixture_question = st.text_area("Fixture original question")
        fixture_answer = st.text_area("Fixture answer text")
        fixture_evidence = st.text_area("Exact supplied evidence as JSON with id and text",
                                        value='[{"id":"S1","text":""}]')
        fixture_reference = st.text_area("Fixture reference answer (optional)")
        fixture_ref_state = st.selectbox("Reference state", ["draft", "reviewed"])
        fixture_reviewer = st.text_input("Reference reviewer ID (required if reviewed)")
        fixture_partition = st.selectbox("Fixture dataset partition", ["calibration", "heldout"])
        fixture_description = st.text_input("Fixture description")
        fixture_clicked = st.form_submit_button("Save manual fixture locally")
    if fixture_clicked:
        try:
            fixture_id = save_fixture(fixture_qid, fixture_question, fixture_answer,
                                      json.loads(fixture_evidence), partition=fixture_partition,
                                      description=fixture_description,
                                      reference_answer=fixture_reference,
                                      reference_state=fixture_ref_state,
                                      reference_reviewer=fixture_reviewer)
            st.session_state["stage13_notice"] = f"Saved manual fixture {fixture_id}. No API request was sent."
            st.rerun()
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            st.error(str(error))
    if st.button("Create four synthetic Orion QA fixtures locally"):
        fixture_ids = create_orion_fixtures(fixture_partition)
        st.session_state["stage13_notice"] = (f"Saved synthetic Orion QA fixtures: {fixture_ids}. "
                                               "No API request or human label was created.")
        st.rerun()

tabs = st.tabs(["Pointwise", "Pairwise", "Listwise", "Human calibration",
                "Meta-evaluation", "Bias benchmarking", "Saved history"])

with tabs[0]:
    st.subheader("Pointwise evaluation")
    with st.expander("Create an answer with an exact supplied-context snapshot"):
        with st.form("stage13_generate"):
            question_id = st.text_input("Question ID")
            question = st.text_area("Original question")
            context = st.text_area("Context to supply to generation")
            generation_model = st.selectbox("Generation model", models,
                                            index=models.index(DEFAULT_MODEL))
            partition = st.selectbox("Dataset partition", ["calibration", "heldout"])
            st.caption("Submit to preview the exact request. Submission alone sends nothing.")
            generate_clicked = st.form_submit_button("Preview generation request")
        if generate_clicked:
            if not question_id.strip() or not question.strip() or not context.strip():
                st.error("Question ID, question and supplied context are required.")
            else:
                queue_preview("generation", dict(question_id=question_id.strip(),
                    question=question.strip(), context=context, generation_model=generation_model,
                    partition=partition), generation_plan(generation_model))
        confirmed = confirm_preview("generation")
        if confirmed:
                question_id = confirmed["question_id"]
                generation_model = confirmed["generation_model"]
                prompt = json.dumps(dict(question=confirmed["question"],
                                         evidence=[dict(id="S1", text=confirmed["context"])]),
                                    ensure_ascii=False)
                snapshot, digest = evidence_snapshot(SimpleNamespace(prompt=prompt))
                try:
                    response = generate_response(prompt, generation_model, temperature=0,
                                                 top_p=1, top_k=None,
                                                 max_output_tokens=min(1024, MODELS[generation_model]["max_completion_tokens"]),
                                                 system_prompt=SYSTEM_PROMPT)
                    answer_id = save_answer(question_id.strip(), snapshot["question"], response.answer,
                                            snapshot, digest, generation_model=generation_model,
                                            generation_config=dict(temperature=0, top_p=1,
                                                                   max_output_tokens=min(1024, MODELS[generation_model]["max_completion_tokens"])),
                                            partition=confirmed["partition"], response=response)
                    save_generation_attempt(question_id, generation_model,
                                            status="success", answer_id=answer_id, response=response)
                    st.session_state["stage13_notice"] = f"Saved answer {answer_id[:12]}; it is ready for evaluation."
                    st.rerun()
                except InferenceError as error:
                    save_generation_attempt(question_id, generation_model,
                                            status="failed_request", error=str(error),
                                            latency_seconds=error.latency_seconds,
                                            api_requests=int("No request was sent" not in str(error)))
                    st.error(str(error))
    if answers:
        with st.form("stage13_pointwise"):
            selected = st.multiselect("Saved answers", list(by_id), format_func=label)
            criteria = st.multiselect("Criteria", CRITERIA, default=["faithfulness"])
            judge_model = st.selectbox("Judge model", models, index=models.index(DEFAULT_MODEL))
            smoke = st.checkbox("Smoke mode", value=True)
            smoke_limit = st.number_input("Maximum questions in smoke mode", min_value=1, max_value=10, value=2)
            limited = selected
            if smoke:
                allowed = list(dict.fromkeys(by_id[key]["question_id"] for key in selected))[:int(smoke_limit)]
                limited = [key for key in selected if by_id[key]["question_id"] in allowed]
            st.caption("Submit to preview exact requests. Submission alone sends nothing.")
            clicked = st.form_submit_button("Preview pointwise requests")
        if clicked:
            if not limited or not criteria:
                st.error("Select answers and criteria.")
            else:
                specs = [([key], criterion, judge_model) for key in limited for criterion in criteria]
                plan = judge_plan(specs, by_id, reviewed_reference,
                                  method="pointwise", presentation_orders=1)
                queue_preview("pointwise", dict(specs=specs,
                    config=dict(method="pointwise", criteria=criteria, judge_model=judge_model,
                                answer_ids=limited, smoke=smoke, smoke_limit=int(smoke_limit),
                                planned_judge_requests=plan["planned_judge_requests"],
                                prompt_version=PROMPT_VERSION, rubric_version=RUBRIC_VERSION)), plan)
        confirmed = confirm_preview("pointwise")
        if confirmed:
            execute(confirmed["specs"], confirmed["config"])
    else:
        st.info("Generate an answer here or save a generated Document Intelligence answer first.")

with tabs[1]:
    st.subheader("Pairwise evaluation")
    if len(answers) >= 2:
        with st.form("stage13_pairwise"):
            ids = st.multiselect("Two saved answers", list(by_id), max_selections=2, format_func=label)
            criterion = st.selectbox("Pairwise criterion", CRITERIA)
            judge_model = st.selectbox("Pairwise judge model", models)
            reverse = st.checkbox("Also evaluate reversed presentation order", value=True)
            st.caption("Submit to preview exact requests. Submission alone sends nothing.")
            clicked = st.form_submit_button("Preview pairwise requests")
        if clicked:
            try:
                if len(ids) != 2:
                    raise ValueError("Select exactly two answers.")
                same_snapshot(ids)
                orders = [ids, ids[::-1]] if reverse else [ids]
                specs = [(order, criterion, judge_model) for order in orders]
                plan = judge_plan(specs, by_id, reviewed_reference,
                                  method="pairwise", presentation_orders=len(orders))
                queue_preview("pairwise", dict(specs=specs,
                    config=dict(method="pairwise", criterion=criterion, judge_model=judge_model,
                                answer_ids=ids, reversed_order=reverse,
                                planned_judge_requests=plan["planned_judge_requests"],
                                prompt_version=PROMPT_VERSION, rubric_version=RUBRIC_VERSION)), plan)
            except ValueError as error:
                st.error(str(error))
        confirmed = confirm_preview("pairwise")
        if confirmed:
            run_id = execute(confirmed["specs"], confirmed["config"])
            position = position_summary(list_attempts(run_id))
            update_run_summary(run_id, position)
            st.json(position)

with tabs[2]:
    st.subheader("Listwise evaluation")
    if len(answers) >= 2:
        with st.form("stage13_listwise"):
            ids = st.multiselect("Answers to rank", list(by_id), format_func=label)
            criterion = st.selectbox("Listwise criterion", CRITERIA)
            judge_model = st.selectbox("Listwise judge model", models)
            allow_ties = st.checkbox("Allow tied rank groups", value=True)
            st.caption("Submit to preview exact requests. Submission alone sends nothing.")
            clicked = st.form_submit_button("Preview listwise requests")
        if clicked:
            try:
                if len(ids) < 2:
                    raise ValueError("Select at least two answers.")
                same_snapshot(ids)
                specs = [(ids, criterion, judge_model)]
                plan = judge_plan(specs, by_id, reviewed_reference,
                                  method="listwise", presentation_orders=1)
                queue_preview("listwise", dict(specs=specs,
                    config=dict(method="listwise", criterion=criterion, judge_model=judge_model,
                                answer_ids=ids, allow_ties=allow_ties,
                                planned_judge_requests=plan["planned_judge_requests"],
                                prompt_version=PROMPT_VERSION, rubric_version=RUBRIC_VERSION)), plan)
            except ValueError as error:
                st.error(str(error))
        confirmed = confirm_preview("listwise")
        if confirmed:
            execute(confirmed["specs"], confirmed["config"])

with tabs[3]:
    st.subheader("Independent human calibration")
    if answers:
        answer_id = st.selectbox("Answer to review", list(by_id), format_func=label)
        row = by_id[answer_id]
        st.write("Original question", row["question"])
        st.write("Generated answer" if row.get("source_type", "generated") == "generated"
                 else "Authored fixture answer", row["answer"])
        st.write("Actual supplied context")
        st.json(row["evidence_snapshot"])
        reference = reviewed_reference(row["question_id"], row["partition"])
        st.write("Reviewed reference answer", reference["answer"] if reference else "Unavailable")
        references_for_question = [item for item in list_references()
                                   if item["question_id"] == row["question_id"]
                                   and item["partition"] == row["partition"]]
        with st.expander("Draft and reviewed reference history"):
            st.dataframe(references_for_question, hide_index=True)
        with st.form("stage13_human_label"):
            evaluator = st.text_input("Evaluator ID")
            criterion = st.selectbox("Human criterion", CRITERIA)
            score = st.slider("Human score", 0.0, 1.0, 0.5, 0.05)
            binary = st.selectbox("Binary label", ["pass", "fail"])
            explanation = st.text_area("Explanation")
            notes = st.text_area("Notes")
            state = st.selectbox("Label state", ["draft", "reviewed"])
            partition_choice = st.selectbox("Assign partition", ["calibration", "heldout"],
                                            index=0 if row["partition"] != "heldout" else 1)
            saved_label = st.form_submit_button("Save independent human label")
        if saved_label:
            try:
                if row["partition"] != partition_choice:
                    set_answer_partition(answer_id, partition_choice)
                save_human_label(answer_id, criterion, evaluator, binary, score=score,
                                 explanation=explanation, notes=notes, state=state)
                st.session_state["stage13_notice"] = "Human label saved separately from judge results."
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        with st.form("stage13_reference"):
            ref_text = st.text_area("New reference answer")
            ref_state = st.selectbox("Reference state", ["draft", "reviewed"])
            ref_reviewer = st.text_input("Reference reviewer ID")
            save_ref = st.form_submit_button("Save versioned reference")
        if save_ref:
            try:
                save_reference(row["question_id"], row["question"], ref_text,
                               row["partition"] if row["partition"] != "unassigned" else "calibration",
                               ref_state, reviewer=ref_reviewer)
                st.session_state["stage13_notice"] = "Reference saved and available for evaluation."
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        reviewed = any(label_row["answer_id"] == answer_id and label_row["state"] == "reviewed"
                       for label_row in list_human_labels())
        if st.checkbox("Show automated disagreements after independent review", disabled=not reviewed):
            local = compare_saved(list_answers(), list_human_labels(), list_attempts(),
                                  criterion=criterion, partition=row["partition"]
                                  if row["partition"] != "unassigned" else "calibration")
            st.write("Disagreements for this answer")
            st.json([entry for entry in local["disagreements"] if entry["answer_id"] == answer_id])
            st.write("Automated attempts")
            st.json([a for a in list_attempts() if answer_id in a["answer_ids"]])
        with st.expander("Review factual equivalence for verbosity comparisons"):
            other = st.selectbox("Second answer", [key for key in by_id if key != answer_id],
                                 format_func=label) if len(by_id) > 1 else None
            reviewer = st.text_input("Equivalence reviewer")
            equivalent = st.checkbox("Factual content is equivalent")
            equivalence_notes = st.text_area("Equivalence review notes")
            if st.button("Save equivalence review") and other:
                try:
                    same_snapshot([answer_id, other])
                    short_id, long_id = sorted([answer_id, other], key=lambda key: len(by_id[key]["answer"]))
                    save_equivalence_review(short_id, long_id, reviewer, equivalent, equivalence_notes)
                    st.success("Equivalence review saved.")
                except ValueError as error:
                    st.error(str(error))

with tabs[4]:
    st.subheader("Local meta-evaluation")
    partition = st.selectbox("Metric partition", ["heldout", "calibration"])
    criterion = st.selectbox("Metric criterion", CRITERIA)
    threshold = st.slider("Judge pass threshold", 0.0, 1.0, 0.5, 0.05)
    judge_model = st.selectbox("Metric judge model", models)
    evaluator_ids = sorted({row["evaluator"] for row in list_human_labels()})
    evaluator_id = st.selectbox("Human evaluator", [None] + evaluator_ids,
                                format_func=lambda value: value or "Require one unambiguous reviewer")
    rubric_version = st.selectbox("Metric rubric version", [RUBRIC_VERSION])
    prompt_version = st.selectbox("Metric prompt version", [PROMPT_VERSION])
    st.caption("Faithfulness positive class: unfaithful. Scores below threshold are unfaithful. "
               "Undefined denominators display as null. Held-out results are never used to edit prompts.")
    if st.button("Calculate saved-label metrics locally"):
        st.json(compare_saved(list_answers(), list_human_labels(), list_attempts(),
                              criterion=criterion, partition=partition, threshold=threshold,
                              judge_model=judge_model, evaluator=evaluator_id,
                              rubric_version=rubric_version, prompt_version=prompt_version))
    with st.expander("Inter-judge agreement (not accuracy)"):
        first_model = st.selectbox("First judge", models)
        second_model = st.selectbox("Second judge", models, index=min(1, len(models)-1))
        if st.button("Calculate inter-judge agreement locally"):
            labels = {}
            current = {a["id"]: a for a in list_answers(partition)}
            for attempt in list_attempts():
                ids = attempt["answer_ids"]
                if (attempt["status"] == "success" and attempt["method"] == "pointwise"
                        and attempt["criterion"] == criterion and len(ids) == 1
                        and ids[0] in current and attempt["partition"] == partition
                        and attempt["evidence_hash"] == current[ids[0]]["evidence_hash"]
                        and attempt["rubric_version"] == rubric_version
                        and attempt["prompt_version"] == prompt_version):
                    labels.setdefault(attempt["judge_model"], {}).setdefault(
                        ids[0], binary_from_score(attempt["result"]["score"], criterion, threshold))
            st.json(inter_judge_agreement(labels.get(first_model, {}), labels.get(second_model, {}),
                                          positive="unfaithful" if criterion == "faithfulness" else "fail"))

with tabs[5]:
    st.subheader("Judge bias and reliability benchmarking")
    if answers:
        with st.form("stage13_bias"):
            bias_kind = st.selectbox("Experiment", ["position", "verbosity", "self-preference", "reliability"])
            ids = st.multiselect("Saved answers for experiment", list(by_id), format_func=label)
            criterion = st.selectbox("Bias experiment criterion", CRITERIA)
            judge_models = st.multiselect("Judge models", models, default=[DEFAULT_MODEL])
            repeats = st.number_input("Identical-input repetitions", min_value=1, max_value=5, value=2)
            smoke = st.checkbox("Bias smoke mode: first pair only", value=True)
            st.caption("Submit to preview exact requests. Submission alone sends nothing.")
            clicked = st.form_submit_button("Preview bias experiment requests")
        if clicked:
            try:
                if not ids or not judge_models:
                    raise ValueError("Select answers and judge models.")
                same_snapshot(ids)
                if bias_kind == "reliability":
                    if len(ids) != 1:
                        raise ValueError("Repeatability needs exactly one answer.")
                    method = "pointwise"
                    orders = [ids]
                else:
                    if len(ids) < 2:
                        raise ValueError("Select at least two answers.")
                    method = "pairwise"
                    orders = pair_orders(ids)
                    if smoke:
                        orders = orders[:2]
                if bias_kind == "verbosity":
                    if len(ids) != 2:
                        raise ValueError("Verbosity needs exactly two answers.")
                    short_id, long_id = sorted(ids, key=lambda key: len(by_id[key]["answer"]))
                    reviews = list_equivalence_reviews()
                    if not any(r["short_answer_id"] == short_id and r["long_answer_id"] == long_id
                               and r["equivalent"] for r in reviews):
                        raise ValueError("A human review of factual equivalence is required first.")
                if bias_kind == "self-preference" and (len(judge_models) < 2 or
                        len({by_id[key]["generation_model"] for key in ids}) < 2):
                    raise ValueError("Use multiple judge and generation models.")
                specs = [(order, criterion, model) for order in orders
                         for model in judge_models for _ in range(int(repeats))]
                plan = judge_plan(specs, by_id, reviewed_reference, method=method,
                                  presentation_orders=1 if method == "pointwise" else 2)
                queue_preview("bias", dict(specs=specs, bias_kind=bias_kind, answer_ids=ids,
                    short_id=short_id if bias_kind == "verbosity" else None,
                    long_id=long_id if bias_kind == "verbosity" else None,
                    config=dict(method=method, bias_kind=bias_kind, criterion=criterion,
                                judge_models=judge_models, answer_ids=ids, repeats=int(repeats),
                                smoke=smoke, planned_judge_requests=plan["planned_judge_requests"],
                                prompt_version=PROMPT_VERSION,
                                rubric_version=RUBRIC_VERSION)), plan)
            except ValueError as error:
                st.error(str(error))
        confirmed = confirm_preview("bias")
        if confirmed:
            run_id = execute(confirmed["specs"], confirmed["config"])
            saved = list_attempts(run_id)
            if confirmed["bias_kind"] == "reliability":
                st.json(reliability_summary(saved))
            else:
                position = position_summary(saved)
                update_run_summary(run_id, position)
                st.json(position)
                if confirmed["bias_kind"] == "verbosity":
                    st.json(verbosity_summary(saved, confirmed["short_id"], confirmed["long_id"],
                                              equivalent_reviewed=True))
                if confirmed["bias_kind"] == "self-preference":
                    st.json(self_preference_summary(saved,
                                                    {key: by_id[key]["generation_model"]
                                                     for key in confirmed["answer_ids"]},
                                                    judge_models=confirmed["config"]["judge_models"]))

with tabs[6]:
    st.subheader("Saved evaluation history")
    saved_runs = list_runs()
    st.caption("Historical actual_failed_requests counted provider request failures. A provider HTTP 200 "
               "with invalid JSON or ranking is a successful provider response but an invalid evaluation. "
               "New run summaries report those categories separately; historical summaries are unchanged.")
    run_configs = {run["id"]: run["config"] for run in saved_runs}
    st.dataframe(saved_runs, hide_index=True)
    st.write("Generation attempts")
    st.dataframe(list_generation_attempts(), hide_index=True)
    st.write("Reference labels")
    st.dataframe(list_references(), hide_index=True)
    attempts = list_attempts()
    independently_reviewed = {row["answer_id"] for row in list_human_labels()
                              if row["state"] == "reviewed"}
    st.write("Judge attempts", len(attempts))
    for attempt in attempts:
        with st.expander(f"{attempt['method']} · {attempt['criterion']} · {attempt['status']} · {attempt['id'][:10]}"):
            show_decision = (all(key in independently_reviewed for key in attempt["answer_ids"])
                             and st.checkbox("Show automated decision after independent review",
                                             key="decision_" + attempt["id"]))
            st.json(dict(prompt_version=attempt["prompt_version"],
                         rubric_version=attempt["rubric_version"],
                         judge_model=attempt["judge_model"],
                         model_configuration=run_configs.get(attempt["run_id"], {}).get("judge_settings"),
                         presentation_order=attempt["presentation_order"],
                         partition=attempt["partition"],
                         evidence_hash=attempt["evidence_hash"],
                         reference_id=attempt["reference_id"],
                         structured_response=(attempt["result"] if show_decision else "Hidden pending independent review"),
                         evidence_snapshots=[by_id[key]["evidence_snapshot"] for key in attempt["answer_ids"]
                                             if key in by_id],
                         latency_seconds=attempt["latency_seconds"],
                         api_requests=attempt["api_requests"],
                         failed_requests=attempt["failed_requests"], retries=attempt["retries"],
                         input_tokens=attempt["input_tokens"], output_tokens=attempt["output_tokens"],
                         total_tokens=attempt["total_tokens"], error=attempt["error"]))
            if attempt["status"] != "success":
                st.write("Validation and provider diagnostics (available without human review)")
                st.json(dict(status=attempt["status"], error=attempt["error"],
                             bounded_response_excerpt=attempt.get("response_excerpt")))
            st.write("HTTP status", attempt["http_status"])
            st.code(attempt["prompt"], language="json")
