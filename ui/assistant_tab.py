"""
AI Assistant tab: an "explain these results" narrative and a chat that
answers questions about the results or forecasting in general (Claude).

The API key comes from Streamlit secrets or the ANTHROPIC_API_KEY
environment variable; it never appears in the code or the page.
"""

import os

import streamlit as st

from src import ai

SETUP_HELP = """**Connect Claude** (needed for the narrative and the chat):

- **Locally:** create `.streamlit/secrets.toml` next to `app.py` containing
  `ANTHROPIC_API_KEY = "sk-ant-..."` (this file is git-ignored; see `.streamlit/secrets.toml.example`).
- **Streamlit Cloud:** app menu → Settings → Secrets → paste the same line.

Get a key at [console.anthropic.com](https://console.anthropic.com/). Usage is billed to that account."""


def api_key() -> str | None:
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # no secrets file at all
        key = None
    return key or os.environ.get("ANTHROPIC_API_KEY")


def render(context: str, has_results: bool) -> None:
    key = api_key()
    if not key:
        st.info(SETUP_HELP)
        return
    client = ai.client(key)
    st.caption(f"Powered by Claude ({ai.MODEL}). Answers are generated from the numbers in this app; "
               "double-check anything important.")

    st.subheader("Explain these results")
    if not has_results:
        st.info("Run the models first (Run tab); then Claude can explain the results.")
    else:
        if st.button("Write the narrative", type="primary"):
            with st.container(border=True):
                st.session_state.narrative = st.write_stream(ai.narrative(client, context))
        elif st.session_state.get("narrative"):
            with st.container(border=True):
                st.markdown(st.session_state.narrative)
        if st.session_state.get("narrative"):
            st.caption("The narrative is included in the printable report (Report tab).")

    st.subheader("Ask the assistant")
    st.caption("Ask about these results (\"why did ARIMA win?\", \"are the intervals trustworthy?\") or "
               "forecasting in general (\"when should I use MASE?\", \"what is conformal prediction?\").")
    history = st.session_state.setdefault("chat", [])
    chat_box = st.container(height=480)
    with chat_box:
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    question = st.chat_input("Ask a question about the results or forecasting")
    c1, _ = st.columns([1, 5])
    if c1.button("Clear chat", disabled=not history):
        st.session_state.chat = []
        st.rerun()
    if question:
        history.append({"role": "user", "content": question})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                answer = st.write_stream(ai.chat(client, history, context if has_results else None))
        history.append({"role": "assistant", "content": answer if isinstance(answer, str) else str(answer)})
