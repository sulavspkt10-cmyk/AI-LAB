"""Session state and small shared display helpers for AI Lab pages."""

from datetime import datetime, timezone
from uuid import uuid4

import streamlit as st

from database import (get_benchmarks, get_experiments, get_manual_runs,
                      save_benchmark, save_experiment, save_manual_evaluation,
                      save_manual_run)
from model_config import MODELS


def init_state():
    if "persistence_migrated" not in st.session_state:
        # Existing browser sessions may still contain entries from the old app.
        for entry in st.session_state.get("experiments", []):
            save_experiment(entry)
        for entry in st.session_state.get("benchmark_history", []):
            save_benchmark(entry)
        for entry in st.session_state.get("manual_history", []):
            save_manual_run(entry)
            for model, evaluation in entry.get("evaluations", {}).items():
                save_manual_evaluation(entry["id"], model, evaluation)
        st.session_state.persistence_migrated = True
    for key, loader in (("experiments", get_experiments),
                        ("benchmark_history", get_benchmarks),
                        ("manual_history", get_manual_runs)):
        if key not in st.session_state:
            st.session_state[key] = loader()
    for key, default in (("last_error", None),
                         ("confirm_clear", False), ("benchmark_running", False),
                         ("manual_running", False)):
        if key not in st.session_state:
            st.session_state[key] = default


def new_entry(**fields):
    return {"id": str(uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **fields}


def model_label(model):
    return MODELS[model]["label"]


def show_inference_error(error):
    st.error(str(error))
    if error.status_code is not None:
        st.write(f"HTTP status code: {error.status_code}")
    if error.raw_response is not None:
        with st.expander("Raw error response"):
            if isinstance(error.raw_response, (dict, list)):
                st.json(error.raw_response)
            else:
                st.code(str(error.raw_response))
