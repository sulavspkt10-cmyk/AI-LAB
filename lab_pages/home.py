"""Home page."""

import streamlit as st


def show_home():
    st.title("AI Lab")
    st.caption("A practical space for learning AI engineering")
    st.write("Choose a workspace from the navigation menu.")
    st.markdown("**Playground** — Send a prompt to one model and inspect its response.")
    st.markdown("**Automated Benchmarking** — Score the same question set across models.")
    st.markdown("**Manual Evaluation** — Compare two responses and rate what matters for your task.")
    st.markdown("**Experiment History** — Revisit your work in this browser session.")
    st.markdown("**Document Intelligence** — Upload a PDF or text file to inspect its contents.")
    st.markdown("**RAG Benchmarking** — Compare local retrieval settings on a fixed, labelled corpus.")
    st.info("RAG Benchmarking runs locally. Response generation and automated model benchmarking use Groq.")


show_home()
