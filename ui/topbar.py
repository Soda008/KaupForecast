"""
The bar above the tabs (it replaces the old sidebar):

    [ Dataset ▾ ] [ ⬆ Upload ] [ 🧩 Columns ] [ 💾 Save / load ] [ ⚙ Settings ]
    description of the data · next-step hint (first-time visitors only)

Each button opens a small pop-out, so nothing sits open on screen. Some
pop-outs are filled later in the page run (frequency needs the data's detected
frequency; save needs the final settings), so render() returns their
containers.
"""

import pandas as pd
import streamlit as st

from src import config_io
from src.data_loader import DataError, numeric_columns
from src.settings import FREQUENCIES
from ui import data_source, state
from ui.tooltips import TIPS

NONE = "(none: single series)"
PICK = "dataset_pick"


def _picked() -> None:
    picked = data_source.options().get(st.session_state[PICK])
    if picked is not None:
        st.session_state[data_source.CHOICE] = picked


def _upload_list() -> None:
    """This session's uploads, each with a button to take it off the Dataset list."""
    names = list(data_source.uploads())
    if not names:
        return
    st.caption("Your uploads (kept until you delete them or close the page)")
    for name in names:
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.markdown(f"📄 {name}")
        right.button("🗑", key=f"del_upload_{name}", on_click=data_source.delete_upload, args=(name,),
                     help=TIPS["delete_upload"])


def render() -> dict:
    """Draw the bar. Returns {"dataset", "columns", "save", "info", "hint"}; dataset is None if the data can't be read."""
    choice = data_source.chosen()
    options = list(data_source.options())
    st.session_state[PICK] = data_source.label(choice)  # keep the picker in step with the current choice

    c = st.columns([3.4, 1, 1, 1.25, 1], vertical_alignment="bottom")
    c[0].selectbox("Dataset", options, key=PICK, on_change=_picked, help=TIPS["dataset"])
    with c[1].popover("⬆ Upload", width="stretch", help=TIPS["upload"]):
        st.file_uploader("CSV file", type=["csv"], key="csv_upload", on_change=data_source.store_upload,
                         args=("csv_upload",),
                         help="One date column and one numeric column. Add a series-id column "
                              "(e.g. 'team', 'store') to forecast many series at once. Each upload is "
                              "added to the Dataset list.")
        _upload_list()
    columns = c[2].popover("🧩 Columns", width="stretch", help=TIPS["columns"])
    save = c[3].popover("💾 Save / load", width="stretch", help=TIPS["save_popover"])
    with c[4].popover("⚙ Settings", width="stretch", help=TIPS["settings"]):
        st.toggle("Colorblind mode", key="colorblind", help=TIPS["colorblind"])
        st.toggle("I've been here before", key=data_source.RETURNING, bind="query-params",
                  persist_state="session", on_change=data_source.returning_changed, help=TIPS["returning"])
    info = st.container()
    hint = st.empty()

    try:
        loaded = data_source.load(choice)
    except DataError as e:
        st.error(f"Data problem: {e} Pick another dataset or upload a different file.")
        return {"dataset": None, "columns": columns, "save": save, "info": info, "hint": hint}
    info.caption(loaded["description"])
    return {"dataset": _column_pickers(columns, loaded), "columns": columns, "save": save, "info": info,
            "hint": hint}


def _column_pickers(panel, loaded: dict) -> dict:
    raw, (guess_date, guess_value, guess_id) = loaded["raw"], loaded["guess"]
    cols = list(raw.columns)
    date_col = panel.selectbox("Date column", cols, index=cols.index(guess_date) if guess_date in cols else 0)
    value_col = panel.selectbox("Value column (target)", cols,
                                index=cols.index(guess_value) if guess_value in cols else min(1, len(cols) - 1))
    id_options = [NONE] + [c for c in cols if c not in (date_col, value_col)]
    id_choice = panel.selectbox("Series id column (optional)", id_options,
                                index=id_options.index(guess_id) if guess_id in id_options else 0,
                                help="For panel data: one row per series per date. One global ML/neural model "
                                     "is trained on all series; statistical models are fitted per series.")
    id_col = None if id_choice == NONE else id_choice
    exog_options = numeric_columns(raw, exclude=(date_col, value_col, id_col))
    st.session_state.exog_cols = [c for c in st.session_state.exog_cols if c in exog_options]
    if exog_options:
        panel.multiselect("Exogenous columns (optional)", exog_options, key="exog_cols",
                          help="Other numeric columns to use as features (e.g. temperature). They are shifted "
                               "by at least the horizon so their future values are known. Used by mlforecast, "
                               "statsforecast models that support exogenous inputs (ARIMA family) and networks "
                               "that accept historical exogenous inputs.")
    return {"raw": raw, "date_col": date_col, "value_col": value_col, "id_col": id_col,
            "name": loaded["name"], "file": loaded["file"]}


def frequency_section(panel) -> None:
    """Frequency and season length, in the Columns pop-out (drawn after the frequency is detected)."""
    panel.selectbox("Frequency", list(FREQUENCIES), key="freq_label",
                    on_change=lambda: state.apply_frequency_defaults(st.session_state.freq_label),
                    help="Data is resampled to this frequency (averaging if needed). Auto-detected when data is loaded.")
    panel.number_input("Season length", min_value=1, max_value=400, key="season_length",
                       help="Periods per seasonal cycle, e.g. 12 for monthly data, 7 for daily.")


def raw_preview(raw: pd.DataFrame, panel) -> None:
    if panel.toggle("Preview the raw file", key="show_raw", help=TIPS["raw_preview"]):
        panel.dataframe(raw.head(50), height=200)


def finish(bar: dict, config: dict, models: list[dict], has_data: bool, has_results: bool) -> None:
    """Fill the parts that need the final settings: the save pop-out and the next-step hint."""
    message = st.session_state.pop("_config_message", None)
    with bar["save"]:
        st.download_button("Save settings (JSON)", data=config_io.to_json(config, models),
                           file_name="forecast_config.json", mime="application/json", width="stretch",
                           help=TIPS["save_settings"])
        st.file_uploader("Load settings (JSON)", type=["json"], key="config_upload",
                         on_change=state.load_config_file, help=TIPS["load_settings"])
    if message:
        getattr(bar["info"], message[0])(message[1])  # under the bar: the pop-out may be closed
    if has_data and not data_source.returning():
        bar["hint"].caption("✓ Results are in: see 🏆 Results, 🩺 Diagnostics and 🖨️ Report." if has_results else
                            "Next: pick models in ⚙️ Model, then click Run in ▶️ Run.")
