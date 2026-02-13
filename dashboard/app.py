"""
CV Document Classifier — Streamlit Dashboard
Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(
    page_title="Document Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("Document Classifier")
st.sidebar.caption("Computer Vision + Local LLM")

page = st.sidebar.radio(
    "Navigate",
    ["Classify Image", "Model Metrics", "LLM Analyzer"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Tech Stack**\n"
    "- PyTorch (ResNet18)\n"
    "- ONNX Runtime\n"
    "- Hugging Face Transformers\n"
    "- Streamlit + Plotly"
)

if page == "Classify Image":
    from dashboard.views import classify_page
    classify_page.render()
elif page == "Model Metrics":
    from dashboard.views import metrics_page
    metrics_page.render()
elif page == "LLM Analyzer":
    from dashboard.views import llm_page
    llm_page.render()
