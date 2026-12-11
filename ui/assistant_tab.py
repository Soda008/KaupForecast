"""
AI Assistant tab: an "explain these results" narrative and a chat that
answers questions about the results or forecasting in general.

Bring your own key: pick a provider (Claude, OpenAI, Gemini, OpenRouter,
Groq, Mistral or any OpenAI-compatible URL), paste a key, choose a model.
The key lives only in this browser session (never saved, logged or shown)
until "Forget key" or closing the tab; usage is billed to that account.
"""

import streamlit as st

from src import ai
from ui import brand
from ui.tooltips import TIPS

BYO_HELP = """**Connect an AI model** to turn on the narrative and the chat. Use your own API key from
any provider below. The key is kept only in this browser session (gone when you click **Forget key**
or close the tab), is never saved or logged, and usage is billed to your account with that provider."""

CONN = "ai_conn"
MODELS = "ai_models"
WIDGETS = ("ai_provider", "ai_key_input", "ai_base_url", "ai_model_pick", "ai_model_typed")


def forget() -> None:
    for k in (CONN, MODELS, *WIDGETS):
        st.session_state.pop(k, None)


def _connect_form() -> None:
    st.info(BYO_HELP)
    provider = st.selectbox("Provider", list(ai.PROVIDERS), key="ai_provider")
    default_url, _, key_page = ai.PROVIDERS[provider]
    with st.form("ai_connect"):
        key = st.text_input("API key", type="password", key="ai_key_input",
                            help="Optional for local servers such as Ollama or LM Studio.")
        base_url = default_url
        if provider == ai.CUSTOM:
            base_url = st.text_input("Base URL", value=default_url, key="ai_base_url",
                                     help="Any OpenAI-compatible endpoint, e.g. Ollama "
                                          "(http://localhost:11434/v1) or LM Studio (http://localhost:1234/v1).")
        if key_page:
            st.caption(f"Get a key: [{key_page}]({key_page})")
        if st.form_submit_button("Connect", type="primary", help=TIPS["connect"]):
            key = key.strip()
            if not key and provider != ai.CUSTOM:
                st.error("Paste an API key first.")
                return
            conn = ai.Connection(provider, key, "", (base_url or "").strip() or None)
            with brand.loading("Checking which models this key can use..."):
                models = ai.list_models(conn)
            st.session_state[CONN] = conn
            st.session_state[MODELS] = models
            st.rerun()


def _model_picker(conn: ai.Connection) -> None:
    suggested = ai.PROVIDERS[conn.provider][1]
    models = st.session_state.get(MODELS) or []
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        if models:
            index = models.index(suggested) if suggested in models else 0
            conn.model = st.selectbox(f"Model ({conn.provider})", models, index=index, key="ai_model_pick")
        else:
            conn.model = st.text_input(f"Model name ({conn.provider})", value=suggested, key="ai_model_typed",
                                       help="The provider didn't return a model list; type the model id.").strip()
    if c2.button("Forget key", width="stretch", help=TIPS["forget_key"]):
        forget()
        st.rerun()


def render(context: str, has_results: bool) -> None:
    conn = st.session_state.get(CONN)
    if conn is None:
        _connect_form()
        return
    _model_picker(conn)
    if not conn.model:
        st.warning("Choose a model to continue.")
        return
    st.caption(f"Powered by {conn.provider} (`{conn.model}`). Answers are generated from the numbers in "
               "this app; double-check anything important.")

    st.subheader("Explain these results")
    if not has_results:
        st.info("Run the models first (Run tab); then the assistant can explain the results.")
    else:
        if st.button("Write the narrative", type="primary", help=TIPS["narrative"]):
            with st.container(border=True):
                st.session_state.narrative = st.write_stream(ai.narrative(conn, context))
                st.session_state.narrative_by = f"{conn.model} ({conn.provider})"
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
    if c1.button("Clear chat", disabled=not history, help=TIPS["clear_chat"]):
        st.session_state.chat = []
        st.rerun()
    if question:
        history.append({"role": "user", "content": question})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                answer = st.write_stream(ai.chat(conn, history, context if has_results else None))
        history.append({"role": "assistant", "content": answer if isinstance(answer, str) else str(answer)})
