"""AI Lab navigation entry point."""

import streamlit as st

from database import initialize_database
from ui_state import init_state


st.set_page_config(page_title="AI Lab", page_icon="🧪", layout="wide")
initialize_database()
init_state()

navigation = st.navigation([
    st.Page("lab_pages/home.py", title="Home", icon="🏠", default=True),
    st.Page("lab_pages/playground.py", title="Playground", icon="💬"),
    st.Page("lab_pages/benchmarking.py", title="Automated Benchmarking", icon="📊"),
    st.Page("lab_pages/manual.py", title="Manual Evaluation", icon="📝"),
    st.Page("lab_pages/history.py", title="Experiment History", icon="🗂️"),
    st.Page("lab_pages/document_intelligence.py", title="Document Intelligence", icon="📄"),
    st.Page("lab_pages/rag_benchmarking.py", title="RAG Benchmarking"),
    st.Page("lab_pages/advanced_evaluation.py", title="Advanced Evaluation"),
])
navigation.run()
