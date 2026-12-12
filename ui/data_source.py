"""
Which data is loaded (a sample or an uploaded CSV) and whether the visitor
said "I've been here before".

The choice lives in session_state rather than in a widget, so it survives the
start screen disappearing and the upload widget moving between screens. Every
upload is kept as bytes in session_state for the same reason, so all of them
stay in the Dataset list until deleted (or the page is closed/refreshed).
"""

import io

import pandas as pd
import streamlit as st

from src import data_loader
from src.settings import SAMPLE_DATASETS

CHOICE = "data_choice"
UPLOADS = "uploads"
RETURNING = "returning"  # toggle key, also the URL query parameter (?returning=true)
FIRST_SAMPLE = next(iter(SAMPLE_DATASETS))


def returning() -> bool:
    """'I've been here before': skip the start screen and the next-step hints."""
    if RETURNING in st.session_state:
        return bool(st.session_state[RETURNING])
    return str(st.query_params.get(RETURNING, "")).lower() in ("true", "1")


def returning_changed() -> None:
    """Callback for the switch: turning it off goes back to the start screen."""
    if not st.session_state.get(RETURNING):
        st.session_state.pop(CHOICE, None)


def chosen() -> dict | None:
    return st.session_state.get(CHOICE)


def choose_sample(name: str) -> None:
    st.session_state[CHOICE] = {"kind": "sample", "name": name}


def uploads() -> dict[str, bytes]:
    """Every CSV uploaded this session, by file name (oldest first). Kept until deleted or the page closes."""
    return st.session_state.setdefault(UPLOADS, {})


def choose_upload(name: str) -> None:
    st.session_state[CHOICE] = {"kind": "upload", "name": name}


def store_upload(widget_key: str) -> None:
    """Callback for a file uploader: add the file to the list (same name = newer copy) and select it."""
    file = st.session_state.get(widget_key)
    if file is not None:
        uploads()[file.name] = file.getvalue()
        choose_upload(file.name)


def delete_upload(name: str) -> None:
    """Remove an upload from the list. If it was loaded, switch to the newest other upload, else the first sample."""
    uploads().pop(name, None)
    choice = chosen()
    if choice and choice["kind"] == "upload" and choice["name"] == name:
        rest = list(uploads())
        if rest:
            choose_upload(rest[-1])
        else:
            choose_sample(FIRST_SAMPLE)


def upload_label(name: str) -> str:
    return f"📄 {name} (your upload)"


def options() -> dict[str, dict]:
    """Dataset-picker entries: label -> choice. Samples first, then this session's uploads."""
    out = {n: {"kind": "sample", "name": n} for n in SAMPLE_DATASETS}
    out.update({upload_label(n): {"kind": "upload", "name": n} for n in uploads()})
    return out


def label(choice: dict) -> str:
    return choice["name"] if choice["kind"] == "sample" else upload_label(choice["name"])


def load(choice: dict) -> dict:
    """
    Read the chosen data. Returns {"raw", "guess": (date, value, id), "description", "file", "name"}.
    Raises DataError with a friendly message.
    """
    if choice["kind"] == "sample":
        raw, meta = data_loader.load_sample(choice["name"])
        return {"raw": raw, "guess": (meta["date_col"], meta["value_col"], meta.get("id_col")),
                "description": meta["description"], "file": f"data/{meta['file']}", "name": choice["name"]}
    raw = data_loader.read_csv(io.BytesIO(uploads()[choice["name"]]))
    guess_date = data_loader.guess_date_column(raw)
    if guess_date is None:
        raise data_loader.DataError("No column in this file looks like dates. A time series needs a "
                                    "date/time column.")
    guess_value = data_loader.guess_value_column(raw, exclude=guess_date)
    guess_id = data_loader.guess_id_column(raw, exclude=(guess_date, guess_value))
    return {"raw": raw, "guess": (guess_date, guess_value, guess_id), "description": "Your uploaded file.",
            "file": choice["name"], "name": choice["name"]}


@st.cache_data(show_spinner=False)
def sample_preview(name: str) -> tuple[pd.Series, pd.Series]:
    """Dates and values of a sample (first series if it has several), for the start-screen cards."""
    raw, meta = data_loader.load_sample(name)
    if meta.get("id_col"):
        raw = raw[raw[meta["id_col"]] == raw[meta["id_col"]].iloc[0]]
    dates = pd.to_datetime(raw[meta["date_col"]], errors="coerce")
    return dates, pd.to_numeric(raw[meta["value_col"]], errors="coerce")
