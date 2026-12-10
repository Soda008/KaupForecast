"""
AI Assistant tab: an "explain these results" narrative and a chat that
answers questions about the results or forecasting in general (Claude).

The owner's key comes from the local .streamlit/secrets.toml or the
ANTHROPIC_API_KEY environment variable. The deployed app deliberately has
no key: visitors paste their own, which lives only in their browser
session (never saved, logged or shown) and is billed to their account.
"""

import os

import streamlit as st

from src import ai

BYO_HELP = """**Use your own Anthropic API key** to turn on the AI narrative and chat.

Get one at [console.anthropic.com](https://console.anthropic.com/) → API Keys. The key is kept only
in this browser session (it's gone when you close the tab), is never saved or logged, and usage is
billed to your Anthropic account."""


def owner_key() -> str | None:
    """The key configured on this machine (secrets.toml or env var), if any."""
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # no secrets file at all
        key = None
    return key or os.environ.get("ANTHROPIC_API_KEY")


def api_key() -> str | None:
    return owner_key() or st.session_state.get("user_api_key") or None


def _key_form() -> None:
    st.info(BYO_HELP)
    entered = st.text_input("Anthropic API key", type="password", placeholder="sk-ant-...",
                            key="user_api_key_input")
    if entered:
        if not entered.strip().startswith("sk-ant-"):
            st.error("That doesn't look like an Anthropic API key (they start with `sk-ant-`).")
        else:
            st.session_state.user_api_key = entered.strip()
            st.rerun()


def render(context: str, has_results: bool) -> None:
    key = api_key()
    if not key:
        _key_form()
        return
    if not owner_key():
        c1, _ = st.columns([1, 4])
        if c1.button("Forget my key"):
            st.session_state.pop("user_api_key", None)
            st.session_state.pop("user_api_key_input", None)
            st.rerun()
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
