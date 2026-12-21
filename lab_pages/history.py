"""Read, filter, inspect, and explicitly delete local records."""

import sqlite3

import streamlit as st

from database import (delete_all, delete_record, filter_history,
                      get_benchmarks, get_experiments, get_manual_runs)
from model_config import MODELS
from rendering import response_markdown
from ui_state import model_label


def clear_history():
    delete_all("experiments")
    st.session_state.experiments.clear()
    st.session_state.pop("selected_experiment", None)
    st.session_state.confirm_clear = False
    st.session_state.last_error = None


def delete_button(kind, record_id):
    key = f"delete_{kind}_{record_id}"
    if st.session_state.get(key):
        st.warning("Delete this saved record and its related results? This cannot be undone.")
        confirm, cancel = st.columns(2)
        if confirm.button("Confirm delete", key=f"confirm_{key}"):
            try:
                delete_record(kind, record_id)
            except sqlite3.Error:
                st.error("The record could not be deleted.")
            else:
                st.session_state[key] = False
                st.session_state.pop({"experiments": "selected_experiment",
                                      "benchmarks": "history_benchmark",
                                      "manual": "history_manual"}[kind], None)
                st.rerun()
        if cancel.button("Cancel delete", key=f"cancel_{key}"):
            st.session_state[key] = False
            st.rerun()
    elif st.button("Delete selected record", key=f"start_{key}"):
        st.session_state[key] = True
        st.rerun()


def show_history():
    st.title("Experiment History")
    st.caption("Local records are shared by browser sessions on this machine. AI Lab is configured for one user on localhost.")
    st.session_state.experiments[:] = get_experiments()
    st.session_state.benchmark_history[:] = get_benchmarks()
    st.session_state.manual_history[:] = get_manual_runs()

    history = st.session_state.experiments
    totals = [entry["result"].total_tokens for entry in history]
    reported = [count for count in totals if count is not None]
    columns = st.columns(2)
    columns[0].metric("Successful experiments", len(history))
    columns[1].metric("Reported tokens", sum(reported) if reported or not history else "Unavailable")
    if len(reported) < len(history):
        st.caption(f"Groq reported total usage for {len(reported)} of {len(history)} experiments.")

    model = st.selectbox("Filter by model", [None, *MODELS],
                         format_func=lambda key: "All models" if key is None else model_label(key))
    query = st.text_input("Search prompts or responses", placeholder="Optional text filter")

    st.subheader("Playground experiments")
    filtered = filter_history("experiments", model=model, query=query)
    if not filtered:
        st.caption("No matching playground experiments.")
    else:
        by_id = {entry["id"]: entry for entry in filtered}
        if st.session_state.get("selected_experiment") not in by_id:
            st.session_state.selected_experiment = next(iter(by_id))
        selected = st.selectbox("Inspect an experiment", list(by_id),
                                format_func=lambda key: f"{by_id[key]['timestamp']} · {by_id[key]['result'].model} · {key[:8]}",
                                key="selected_experiment")
        entry = by_id[selected]
        result = entry["result"]
        request = result.request_payload
        st.caption(f"Experiment {selected} · Completed {entry['timestamp']}")
        st.text("Prompt")
        st.code(request["messages"][-1]["content"], language=None, wrap_lines=True)
        st.caption(f"Temperature {request['temperature']} · Top-P {request['top_p']} · Maximum output tokens {request['max_completion_tokens']} · Top-K omitted")
        st.subheader("Generated response")
        st.markdown(response_markdown(result.answer), unsafe_allow_html=False)
        st.subheader("Inference metrics")
        st.text(f"Model: {result.model}")
        columns = st.columns(2)
        columns[0].metric("HTTP status", str(result.status_code))
        columns[1].metric("Latency", f"{result.latency_seconds:.2f} s" if result.latency_seconds is not None else "Unavailable")
        for column, (label, value) in zip(st.columns(3), (
            ("Input tokens", result.input_tokens), ("Output tokens", result.output_tokens),
            ("Total tokens", result.total_tokens),
        )):
            column.metric(label, value if value is not None else "Unavailable")
        st.write("Finish reason:", result.finish_reason if result.finish_reason is not None else "Unavailable")
        with st.expander("Request JSON (credentials excluded)", expanded=True):
            st.json(result.request_payload)
        with st.expander("Raw JSON response"):
            st.json(result.raw_response)

        if st.session_state.get("confirm_clear"):
            st.warning("Delete every saved playground experiment? This cannot be undone.")
            confirm, cancel = st.columns(2)
            confirm.button("Confirm clear", on_click=clear_history)
            cancel.button("Cancel", on_click=st.session_state.update,
                          args=({"confirm_clear": False},))
        else:
            st.button("Clear history", on_click=st.session_state.update,
                      args=({"confirm_clear": True},))
        delete_button("experiments", selected)

    st.subheader("Automated benchmarks")
    benchmarks = filter_history("benchmarks", model=model, query=query)
    if not benchmarks:
        st.caption("No matching benchmarks.")
    else:
        by_id = {run["id"]: run for run in benchmarks}
        if st.session_state.get("history_benchmark") not in by_id:
            st.session_state.history_benchmark = next(iter(by_id))
        selected = st.selectbox("Inspect a saved benchmark", list(by_id),
                                format_func=lambda key: f"{by_id[key]['timestamp']} · {by_id[key]['dataset']} · {key[:8]}",
                                key="history_benchmark")
        run = by_id[selected]
        st.write("Dataset:", run["dataset"])
        st.write("Models:", ", ".join(run["models"]))
        st.write("Parameters:", run["parameters"])
        st.write("Summary:", run["summary"])
        for row in run["results"]:
            with st.expander(f"{row['model']} · {row['question_id']} · {row['status']}"):
                st.write("Prompt:", row["prompt"])
                st.write("Expected:", row["expected_answer"])
                st.write("Generated:", row["generated_answer"] or "Unavailable")
                st.write("Correct:", row["correct"] if row["correct"] is not None else "Unavailable")
                if row["error"]:
                    st.error(row["error"])
        delete_button("benchmarks", selected)

    st.subheader("Manual evaluations")
    manual_runs = filter_history("manual", model=model, query=query)
    if not manual_runs:
        st.caption("No matching manual comparisons.")
    else:
        by_id = {run["id"]: run for run in manual_runs}
        if st.session_state.get("history_manual") not in by_id:
            st.session_state.history_manual = next(iter(by_id))
        selected = st.selectbox("Inspect a manual comparison", list(by_id),
                                format_func=lambda key: f"{by_id[key]['timestamp']} · {key[:8]}",
                                key="history_manual")
        run = by_id[selected]
        st.write("Prompt:", run["prompt"])
        st.write("Parameters:", run["parameters"])
        for item_model in run["models"]:
            outcome = run["outcomes"][item_model]
            with st.expander(f"{item_model} · {outcome['status']}"):
                if outcome["result"] is not None:
                    st.markdown(response_markdown(outcome["result"].answer), unsafe_allow_html=False)
                    st.write("Tokens:", outcome["result"].total_tokens if outcome["result"].total_tokens is not None else "Unavailable")
                    st.write("Latency:", outcome["result"].latency_seconds)
                if outcome["error"]:
                    st.error(outcome["error"])
                if outcome.get("latency_seconds") is not None and outcome["result"] is None:
                    st.write("Request latency:", outcome["latency_seconds"])
                saved = run["evaluations"].get(item_model)
                if saved:
                    st.write(f"{saved['score']['percentage']:.1f}% ({saved['score']['mode']})")
                    st.write("Criteria:", saved["criteria"])
                    st.write("Ratings:", saved["ratings"])
                    st.write("Weights:", saved["score"]["weights"])
                    st.write("Contributions (percentage points):", saved["score"]["contributions"])
                    st.write("Comments:", saved["comment"] or "None")
        delete_button("manual", selected)


show_history()
