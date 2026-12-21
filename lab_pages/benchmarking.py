"""Automated dataset benchmarking page."""

from pathlib import Path
import sqlite3

import streamlit as st

from comparison import MAX_BENCHMARK_REQUESTS, benchmark_models
from database import get_benchmarks, save_benchmark
from evaluation import load_dataset
from model_config import DEFAULT_MODEL, MODELS
from ui_state import model_label, new_entry


def show_benchmark_metrics(summary):
    for column, (label, key) in zip(st.columns(5), (
        ("Questions attempted", "questions_attempted"),
        ("Successful requests", "successful_requests"),
        ("Failed requests", "failed_requests"),
        ("Correct answers", "correct_answers"),
        ("Incorrect answers", "incorrect_answers"),
    )):
        column.metric(label, summary[key])
    for column, (label, value) in zip(st.columns(4), (
        ("Accuracy", f"{summary['accuracy']:.1%}" if summary["accuracy"] is not None else "Unavailable"),
        ("Success rate", f"{summary['success_rate']:.1%}" if summary["success_rate"] is not None else "Unavailable"),
        ("Average latency", f"{summary['average_latency_seconds']:.2f} s" if summary["average_latency_seconds"] is not None else "Unavailable"),
        ("Total token consumption", summary["total_tokens"] if summary["total_tokens"] is not None else "Unavailable"),
    )):
        column.metric(label, value)
    if summary["token_reports"] < summary["successful_requests"]:
        st.caption(f"Token usage was reported for {summary['token_reports']} of {summary['successful_requests']} successful requests; a complete total is unavailable.")
    if summary["not_attempted"]:
        st.caption(f"{summary['not_attempted']} question-model pairs were not attempted.")


def show_benchmarking():
    st.title("Automated Benchmarking")
    dataset_paths = sorted((Path(__file__).parent.parent / "datasets").glob("*.json"))
    if not dataset_paths:
        st.info("Add a JSON file to datasets/ to run a benchmark.")
        return
    dataset_path = st.selectbox("Evaluation dataset", dataset_paths,
                                format_func=lambda path: path.name)
    try:
        questions = load_dataset(dataset_path)
    except (OSError, ValueError) as error:
        st.error(f"Could not load the evaluation dataset: {error}")
        return
    st.caption(f"{len(questions)} questions in this dataset. Scores use the expected answers in JSON.")
    selected_models = st.multiselect("Models to compare", list(MODELS),
                                     default=[DEFAULT_MODEL], format_func=model_label)
    request_count = len(questions) * len(selected_models)
    st.caption(f"This run will make up to {request_count} sequential requests, with a short pause between them.")
    if request_count > MAX_BENCHMARK_REQUESTS:
        st.warning(f"Choose at most {MAX_BENCHMARK_REQUESTS} model-question pairs per run.")
    if st.button("Start Benchmark", disabled=st.session_state.benchmark_running):
        if not questions or not selected_models:
            st.warning("Select a nonempty dataset and at least one model.")
        elif request_count > MAX_BENCHMARK_REQUESTS:
            st.warning("Reduce the number of models or questions before starting.")
        else:
            st.session_state.benchmark_running = True
            progress = st.progress(0, text="Benchmark starting...")
            try:
                benchmark = benchmark_models(
                    questions, selected_models,
                    progress=lambda done, total: progress.progress(
                        done / total, text=f"Processed {done} of {total} question-model pairs"),
                )
            except ValueError as error:
                st.error(str(error))
            else:
                entry = new_entry(dataset=dataset_path.name, models=list(selected_models), **benchmark)
                try:
                    save_benchmark(entry)
                except sqlite3.Error:
                    st.error("The benchmark completed, but could not be saved to the local database.")
                else:
                    st.session_state.benchmark_history.append(entry)
                    st.session_state.selected_benchmark = entry["id"]
                    st.success("Benchmark completed and saved.")
            finally:
                st.session_state.benchmark_running = False
                progress.empty()

    st.session_state.benchmark_history[:] = get_benchmarks()
    history = st.session_state.benchmark_history
    if not history:
        st.caption("Benchmarks you start will appear here for this session.")
        return
    by_id = {entry["id"]: entry for entry in reversed(history)}
    selected = st.selectbox("Inspect a benchmark", list(by_id),
                            format_func=lambda key: f"{by_id[key]['timestamp']} · {by_id[key]['dataset']} · {key[:8]}",
                            key="selected_benchmark")
    benchmark = by_id[selected]
    if benchmark["stop_reason"]:
        st.warning(f"Benchmark stopped: {benchmark['stop_reason']}")
    st.subheader("Overall results")
    show_benchmark_metrics(benchmark["summary"])
    for model, summary in benchmark["by_model"].items():
        with st.expander(f"Model metrics: {model_label(model)}"):
            show_benchmark_metrics(summary)
    st.subheader("Individual question results")
    for row in benchmark["results"]:
        status = ("Correct" if row["correct"] else "Incorrect") if row["status"] == "success" else (
            "Failed request" if row["status"] == "failed_request" else "Not attempted")
        with st.expander(f"{row['model']} · {row['question_id']} · {status}"):
            st.write(f"Category: {row['category']} · Evaluation: {row['evaluation_method']}")
            st.write("Prompt:", row["prompt"])
            st.write("Expected answer:", row["expected_answer"])
            st.write("Generated answer:", row["generated_answer"] if row["generated_answer"] is not None else "Unavailable")
            st.write("Status:", status)
            if row["error"]:
                st.error(row["error"])
            if row["http_status"] is not None:
                st.write("HTTP status:", row["http_status"])
            if row["latency_seconds"] is not None:
                st.write("Latency:", f"{row['latency_seconds']:.2f} s")
            st.write("Tokens:", row["total_tokens"] if row["total_tokens"] is not None else "Unavailable")


show_benchmarking()
