"""
Sidebar: the data (source, columns, frequency), saving / loading configs and
app settings. Everything about the models lives in the tabs.

It unfolds step by step so it never shows more than the next decision:
  1. Choose data         always
  2. Columns & frequency once data is loaded (folded for samples, whose
                         columns are already known; open for uploads)
  3. Save / load         once data is loaded, folded
  Settings               always, at the bottom
"""

import pandas as pd
import streamlit as st

from src import config_io, data_loader
from src.settings import FREQUENCIES, SAMPLE_DATASETS
from ui import state
from ui.tooltips import TIPS

NONE = "(none: single series)"


def data_section():
    """
    Step 1, then step 2's column pickers. Returns (dataset, panel): dataset is
    {"raw", "date_col", "value_col", "id_col", "name", "file"} or None, and
    panel is the step-2 container the frequency widgets are added to later.
    """
    sb = st.sidebar
    sb.header("1. Choose data")
    source = sb.radio("Data source", ["Sample dataset", "Upload CSV"], horizontal=True, help=TIPS["data_source"])
    try:
        if source == "Sample dataset":
            name = sb.selectbox("Dataset", list(SAMPLE_DATASETS), help=TIPS["dataset"])
            raw, meta = data_loader.load_sample(name)
            sb.caption(meta["description"])
            guess_date, guess_value, guess_id = meta["date_col"], meta["value_col"], meta.get("id_col")
            file_name = f"data/{meta['file']}"
        else:
            file = sb.file_uploader("CSV file", type=["csv"],
                                    help="One date column and one numeric column. Add a series-id column "
                                         "(e.g. 'team', 'store') to forecast many series at once.")
            if file is None:
                sb.caption("Upload a file to continue.")
                return None, None
            name = file_name = file.name
            raw = data_loader.read_csv(file)
            guess_date = data_loader.guess_date_column(raw)
            if guess_date is None:
                sb.error("No column in this file looks like dates. A time series needs a date/time column.")
                return None, None
            guess_value = data_loader.guess_value_column(raw, exclude=guess_date)
            guess_id = data_loader.guess_id_column(raw, exclude=(guess_date, guess_value))
    except data_loader.DataError as e:
        sb.error(str(e))
        return None, None

    panel = sb.expander("2. Columns & frequency" + (" (auto-detected)" if source == "Sample dataset" else ""),
                        expanded=source == "Upload CSV")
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

    exog_options = data_loader.numeric_columns(raw, exclude=(date_col, value_col, id_col))
    st.session_state.exog_cols = [c for c in st.session_state.exog_cols if c in exog_options]
    if exog_options:
        panel.multiselect("Exogenous columns (optional)", exog_options, key="exog_cols",
                          help="Other numeric columns to use as features (e.g. temperature). They are shifted "
                               "by at least the horizon so their future values are known. Used by mlforecast, "
                               "statsforecast models that support exogenous inputs (ARIMA family) and networks "
                               "that accept historical exogenous inputs.")
    return ({"raw": raw, "date_col": date_col, "value_col": value_col, "id_col": id_col,
             "name": name, "file": file_name}, panel)


def frequency_section(panel) -> None:
    """Frequency and season length, inside step 2 (drawn after the data's frequency is detected)."""
    panel.selectbox("Frequency", list(FREQUENCIES), key="freq_label",
                    on_change=lambda: state.apply_frequency_defaults(st.session_state.freq_label),
                    help="Data is resampled to this frequency (averaging if needed). Auto-detected when data is loaded.")
    panel.number_input("Season length", min_value=1, max_value=400, key="season_length",
                       help="Periods per seasonal cycle, e.g. 12 for monthly data, 7 for daily.")


def raw_preview(raw: pd.DataFrame, panel) -> None:
    if panel.toggle("Preview the raw file", key="show_raw", help=TIPS["raw_preview"]):
        panel.dataframe(raw.head(50), height=200)


def next_step_hint(has_results: bool) -> None:
    if has_results:
        st.sidebar.caption("✓ Results are in: see 🏆 Results, 🩺 Diagnostics and 🖨️ Report.")
    else:
        st.sidebar.caption("✓ Data ready. Next: pick models in ⚙️ Model, then click Run in ▶️ Run.")


def config_file_section(config: dict, models: list[dict]) -> None:
    """Step 3: download the current settings as JSON, or upload a saved JSON config."""
    message = st.session_state.pop("_config_message", None)
    with st.sidebar.expander("3. Save / load settings", expanded=message is not None):
        st.download_button("Save settings (JSON)", data=config_io.to_json(config, models),
                           file_name="forecast_config.json", mime="application/json", width="stretch",
                           help=TIPS["save_settings"])
        st.file_uploader("Load settings (JSON)", type=["json"], key="config_upload",
                         on_change=state.load_config_file, help=TIPS["load_settings"])
        if message:
            getattr(st, message[0])(message[1])


def settings_section() -> None:
    """App settings (look and accessibility), always at the bottom."""
    sb = st.sidebar
    sb.divider()
    sb.toggle("Colorblind mode", key="colorblind", help=TIPS["colorblind"])
