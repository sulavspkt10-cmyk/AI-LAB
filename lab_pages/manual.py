"""Human rating workspace for comparing two model responses."""

import streamlit as st
import sqlite3

from database import get_manual_runs, save_manual_evaluation, save_manual_run
from evaluation import MANUAL_CRITERIA, score_manual
from manual_comparison import compare_two_models
from model_config import MODELS
from rendering import response_markdown
from ui_state import model_label, new_entry


def show_manual():
    st.title("Manual Evaluation")
    st.caption("Send one prompt to two models, then rate each response using the criteria that matter to you.")
    draft = st.session_state.get("manual_draft", {})
    for key, value in (
        ("manual_model_a", draft.get("model_a", list(MODELS)[0])),
        ("manual_model_b", draft.get("model_b", list(MODELS)[1])),
        ("manual_prompt", draft.get("prompt", "")),
        ("manual_temperature", draft.get("temperature", 0.7)),
        ("manual_top_p", draft.get("top_p", 0.95)),
        ("manual_max_tokens", draft.get("max_output_tokens", 256)),
    ):
        if key not in st.session_state:
            st.session_state[key] = value
    model_keys = list(MODELS)
    model_a = st.selectbox("First model", model_keys, format_func=model_label,
                           key="manual_model_a")
    model_b = st.selectbox("Second model", model_keys,
                           format_func=model_label, key="manual_model_b")
    prompt = st.text_area("Custom prompt", height=150, key="manual_prompt")
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0,
                            step=0.01, key="manual_temperature")
    top_p = st.slider("Top-P", min_value=0.01, max_value=1.0,
                      step=0.01, key="manual_top_p")
    ceiling = min(MODELS[model_a]["max_completion_tokens"],
                  MODELS[model_b]["max_completion_tokens"])
    max_output_tokens = st.number_input("Maximum output tokens", min_value=1,
                                        max_value=ceiling, step=1,
                                        key="manual_max_tokens")
    st.session_state.manual_draft = {
        "model_a": model_a, "model_b": model_b, "prompt": prompt,
        "temperature": temperature, "top_p": top_p,
        "max_output_tokens": int(max_output_tokens),
    }
    if model_a == model_b:
        st.warning("Select two different models to compare.")
    if st.button("Generate both responses", type="primary",
                 disabled=st.session_state.manual_running):
        if model_a == model_b:
            st.error("Select two different models.")
        elif not prompt.strip():
            st.error("Enter a prompt before generating responses.")
        else:
            st.session_state.manual_running = True
            try:
                with st.spinner("Generating responses sequentially..."):
                    outcomes = compare_two_models(
                        prompt, [model_a, model_b], temperature=temperature,
                        top_p=top_p, max_output_tokens=int(max_output_tokens),
                    )
            except ValueError as error:
                st.error(str(error))
            else:
                entry = new_entry(prompt=prompt.strip(), models=[model_a, model_b],
                                  parameters={"temperature": temperature, "top_p": top_p,
                                              "max_output_tokens": int(max_output_tokens)},
                                  outcomes=outcomes, evaluations={})
                try:
                    save_manual_run(entry)
                except sqlite3.Error:
                    st.error("The comparison completed, but could not be saved to the local database.")
                else:
                    st.session_state.manual_history.append(entry)
                    st.session_state.selected_manual_run = entry["id"]
                    st.success("Comparison saved. Rate the responses below.")
            finally:
                st.session_state.manual_running = False

    st.session_state.manual_history[:] = get_manual_runs()
    history = st.session_state.manual_history
    if not history:
        st.caption("Generated comparisons will appear here for this session.")
        return
    by_id = {entry["id"]: entry for entry in reversed(history)}
    selected = st.selectbox("Inspect a comparison", list(by_id),
                            format_func=lambda key: f"{by_id[key]['timestamp']} · {key[:8]}",
                            key="selected_manual_run")
    run = by_id[selected]
    st.caption(f"Prompt: {run['prompt']} · Temperature {run['parameters']['temperature']} · Top-P {run['parameters']['top_p']} · Maximum tokens {run['parameters']['max_output_tokens']}")
    st.subheader("Responses and ratings")
    form = st.session_state.setdefault("manual_form_drafts", {}).setdefault(selected, {})
    criteria_key = f"criteria_{selected}"
    if criteria_key not in st.session_state:
        st.session_state[criteria_key] = form.get("criteria", list(MANUAL_CRITERIA))
    criteria = st.multiselect("Evaluation criteria", MANUAL_CRITERIA,
                              key=criteria_key)
    form["criteria"] = list(criteria)
    mode_key = f"mode_{selected}"
    if mode_key not in st.session_state:
        st.session_state[mode_key] = form.get("mode", "Unweighted")
    mode = st.radio("Scoring mode", ["Unweighted", "Weighted"], horizontal=True,
                    key=mode_key)
    form["mode"] = mode
    weights = None
    if mode == "Weighted" and criteria:
        st.caption("Assign weights for the task. Selected weights must total 100%.")
        weights = {}
        for name in criteria:
            key = f"weight_{selected}_{name}"
            if key not in st.session_state:
                st.session_state[key] = form.setdefault("weights", {}).get(name, 0.0)
            weights[name] = st.number_input(f"{name} weight (%)", min_value=0.0,
                                            max_value=100.0, step=1.0, key=key)
            form["weights"][name] = weights[name]
        total_weight = sum(weights.values())
        st.write(f"Total weight: {total_weight:.1f}%")
        if abs(total_weight - 100) > 1e-6:
            st.warning("Weights must total 100% before scores can be saved.")
    if not criteria:
        st.info("Select at least one criterion to rate responses.")

    for column, model in zip(st.columns(2), run["models"]):
        with column:
            st.subheader(model_label(model))
            outcome = run["outcomes"][model]
            if outcome["status"] == "failed_request":
                st.error(f"Request failed: {outcome['error']}")
                if outcome["http_status"] is not None:
                    st.write("HTTP status:", outcome["http_status"])
                if outcome.get("latency_seconds") is not None:
                    st.write("Request latency:", f"{outcome['latency_seconds']:.2f} s")
                continue
            if outcome["status"] == "not_attempted":
                st.warning("Request not attempted after a provider error.")
                continue
            result = outcome["result"]
            st.markdown(response_markdown(result.answer), unsafe_allow_html=False)
            st.caption(f"Latency {result.latency_seconds:.2f} s · Tokens {result.total_tokens if result.total_tokens is not None else 'Unavailable'}")
            ratings = {}
            for name in criteria:
                key = f"rating_{selected}_{model}_{name}"
                saved_rating = form.setdefault("ratings", {}).get(model, {}).get(name)
                if key not in st.session_state and saved_rating is not None:
                    st.session_state[key] = saved_rating
                ratings[name] = st.selectbox(f"{name} (1–5)", [1, 2, 3, 4, 5],
                                             index=None, placeholder="Choose a rating",
                                             key=key)
                form["ratings"].setdefault(model, {})[name] = ratings[name]
            comment_key = f"comment_{selected}_{model}"
            if comment_key not in st.session_state:
                st.session_state[comment_key] = form.setdefault("comments", {}).get(model, "")
            comment = st.text_area("Evaluation comments", key=comment_key)
            form["comments"][model] = comment
            score = None
            if criteria and all(value is not None for value in ratings.values()):
                try:
                    score = score_manual(ratings, criteria, weights)
                except ValueError as error:
                    st.warning(str(error))
                else:
                    st.metric("Overall quality score", f"{score['percentage']:.1f}%")
                    if mode == "Weighted":
                        for name, contribution in score["contributions"].items():
                            st.write(f"{name}: {contribution:.1f} percentage points")
            if st.button("Save evaluation", key=f"save_{selected}_{model}"):
                if score is None:
                    st.error("Complete every selected rating and ensure weights total 100%.")
                else:
                    evaluation = {
                        "criteria": list(criteria), "ratings": dict(ratings),
                        "comment": comment, "score": score,
                    }
                    try:
                        save_manual_evaluation(run["id"], model, evaluation)
                    except (sqlite3.Error, ValueError):
                        st.error("The evaluation could not be saved to the local database.")
                    else:
                        run["evaluations"][model] = evaluation
                        st.success("Evaluation saved.")
            saved = run["evaluations"].get(model)
            if saved:
                st.caption(f"Saved score: {saved['score']['percentage']:.1f}% ({saved['score']['mode']}).")


show_manual()
