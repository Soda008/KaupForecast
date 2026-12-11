"""
"Give it to me in plain English": a button that sends one section of the app
(as text) to the connected AI model and shows an everyday-language version.

The answer is remembered per section and per content, so it stays on screen
across reruns but disappears when the numbers behind it change.
"""

import hashlib

import streamlit as st

from src import ai
from ui.tooltips import TIPS

LABEL = "🗣️ Give it to me in plain English"


def button(key: str, topic: str, text: str) -> None:
    """Draw the button for one section; `text` is what gets translated."""
    store = f"_plain_{key}"
    digest = hashlib.sha1(text.encode()).hexdigest()
    saved = st.session_state.get(store)
    if saved and saved[0] != digest:
        st.session_state.pop(store)
        saved = None
    if st.button(LABEL, key=f"plain_btn_{key}", help=TIPS["plain_english"]):
        conn = st.session_state.get("ai_conn")
        if conn is None or not conn.model:
            st.info("Connect an AI model in the **🤖 AI Assistant** tab first (bring your own key), "
                    "then click this again.")
            return
        with st.container(border=True):
            answer = st.write_stream(ai.plain_english(conn, topic, text))
        st.session_state[store] = (digest, answer if isinstance(answer, str) else str(answer))
    elif saved:
        with st.container(border=True):
            st.markdown(saved[1])
