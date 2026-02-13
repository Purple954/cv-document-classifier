"""LLM Analyzer page: query the fine-tuned local LLM."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

MODEL_DIR = Path(__file__).parent.parent.parent / "models" / "finetuned_llm"

EXAMPLE_QUESTIONS = [
    "What is the excess on a motor insurance policy?",
    "How do you detect insurance fraud?",
    "What is a fraud risk score?",
    "What does comprehensive cover include?",
    "What is a vehicle write-off?",
    "What are the common types of motor claims?",
    "What is first notification of loss?",
    "What health and safety requirements apply to office workers?",
]


def render():
    st.title("Local LLM Analyzer")
    st.caption("Query a fine-tuned language model running locally (no cloud API)")

    if not MODEL_DIR.exists():
        st.warning(
            "Fine-tuned model not found. Train it first:\n\n"
            "```bash\npython -m src.llm_analyzer\n```"
        )
        return

    st.info(
        "This model runs **entirely locally** — no API calls, no cloud. "
        "Ideal for edge deployment on resource-constrained devices."
    )

    # Example questions
    with st.expander("Example questions", expanded=False):
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if st.button(q, key=f"llm_example_{i}", use_container_width=True):
                st.session_state["llm_pending"] = q

    # Chat
    if "llm_messages" not in st.session_state:
        st.session_state.llm_messages = []

    for msg in st.session_state.llm_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    pending = st.session_state.pop("llm_pending", None)
    user_input = st.chat_input("Ask the local LLM...")
    active = user_input or pending

    if active:
        st.session_state.llm_messages.append({"role": "user", "content": active})
        with st.chat_message("user"):
            st.markdown(active)

        with st.chat_message("assistant"):
            with st.spinner("Generating (local inference)..."):
                try:
                    from src.llm_analyzer import generate
                    response = generate(active)
                except Exception as e:
                    response = f"Error: {str(e)}"

            st.markdown(response)

        st.session_state.llm_messages.append({"role": "assistant", "content": response})

    # Clear
    if st.session_state.llm_messages:
        if st.sidebar.button("Clear LLM Chat"):
            st.session_state.llm_messages = []
            st.rerun()

    # Model details
    st.markdown("---")
    st.subheader("Model Details")
    st.write("**Base model:** DistilGPT2 (82M parameters)")
    st.write("**Fine-tuning:** LoRA-style on 20 domain-specific Q&A pairs")
    st.write("**Inference:** CPU-only, no GPU required")
    st.write("**Use case:** Edge deployment, offline operation, data privacy")
