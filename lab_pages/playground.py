"""Single-prompt inference workspace."""

import streamlit as st
import sqlite3

from database import save_experiment
from inference import InferenceError, generate_response
from model_config import MODELS
from ui_state import model_label, new_entry, show_inference_error


def show_playground():
    st.title("Playground")
    draft = st.session_state.get("playground_draft", {})
    model = st.selectbox("Model", list(MODELS), format_func=model_label,
                         index=list(MODELS).index(draft.get("model", list(MODELS)[0])))
    prompt = st.text_area("Prompt", placeholder="Ask the model something...", height=160,
                          value=draft.get("prompt", ""))
    temperature = st.slider("Temperature", 0.0, 2.0, draft.get("temperature", 0.7), 0.01)
    st.slider("Top-K", 1, 100, 40, 1, disabled=True,
              help="This parameter is not supported by the selected Groq chat route.")
    st.caption("Top-K is disabled and is not sent to Groq.")
    top_p = st.slider("Top-P", 0.01, 1.0, draft.get("top_p", 0.95), 0.01)
    max_output_tokens = st.number_input("Maximum output tokens", min_value=1,
                                        max_value=MODELS[model]["max_completion_tokens"],
                                        value=min(draft.get("max_output_tokens", 256),
                                                  MODELS[model]["max_completion_tokens"]), step=1)
    st.session_state.playground_draft = {
        "model": model, "prompt": prompt, "temperature": temperature,
        "top_p": top_p, "max_output_tokens": int(max_output_tokens),
    }
    if st.button("Generate Response", type="primary"):
        st.session_state.last_error = None
        if not prompt.strip():
            st.session_state.last_error = InferenceError("Please enter a prompt before generating a response.")
        else:
            with st.spinner("Generating response..."):
                try:
                    result = generate_response(prompt=prompt, model=model,
                                               temperature=temperature, top_p=top_p,
                                               top_k=None, max_output_tokens=int(max_output_tokens))
                except InferenceError as error:
                    st.session_state.last_error = error
                else:
                    entry = new_entry(result=result)
                    try:
                        save_experiment(entry)
                    except sqlite3.Error:
                        st.error("The response was generated, but could not be saved to the local database.")
                    else:
                        st.session_state.experiments.append(entry)
                        st.session_state.selected_experiment = entry["id"]
                        st.session_state.confirm_clear = False
                        st.success("Response generated and saved. Open Experiment History to inspect it.")
    if st.session_state.last_error is not None:
        show_inference_error(st.session_state.last_error)


show_playground()
