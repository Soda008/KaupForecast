"""
Sidebar widgets: dataset selection, model configuration, and saving /
loading configs.

Every model setting is stored in st.session_state under the same key used
in DEFAULT_CONFIG. That makes loading a JSON config trivial: write its
values into session_state and the widgets pick them up.
"""

import pandas as pd
import streamlit as st

from src import config_io, data_loader
from src.settings import (DEFAULT_CONFIG, FREQUENCIES, METRICS, ML_MODELS,
                          NEURAL_MODELS, SAMPLE_DATASETS, STATS_MODELS)


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------
def init_state() -> None:
    """Fill session_state with default settings on first run."""
    for key, value in DEFAULT_CONFIG.items():
        st.session_state.setdefault(key, value)


def current_config() -> dict:
    """Collect the current settings from session_state."""
    return {key: st.session_state[key] for key in DEFAULT_CONFIG}


def _apply_frequency_defaults(freq_label: str) -> None:
    """Reset season length, horizon and ML lags to sensible values for a frequency."""
    _, season, horizon = FREQUENCIES[freq_label]
    st.session_state.season_length = season
    st.session_state.horizon = horizon
    st.session_state.ml_lags = f"1, {season}" if season > 1 else "1, 2, 3"


def sync_frequency_with_data(data_signature: str, inferred_label: str) -> None:
    """When a new dataset is loaded, select its inferred frequency and clear old results."""
    if st.session_state.get("_data_signature") != data_signature:
        st.session_state._data_signature = data_signature
        st.session_state.pop("results", None)
        st.session_state.freq_label = inferred_label
        _apply_frequency_defaults(inferred_label)


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def data_section() -> tuple[pd.DataFrame, str, str, str] | None:
    """
    Let the user pick a sample dataset or upload a CSV, then choose columns.
    Returns (raw_df, date_col, value_col, dataset_name) or None if not ready.
    """
    st.sidebar.header("1. Data")
    source = st.sidebar.radio("Data source", ["Sample dataset", "Upload CSV"], horizontal=True)

    try:
        if source == "Sample dataset":
            name = st.sidebar.selectbox("Dataset", list(SAMPLE_DATASETS))
            raw, meta = data_loader.load_sample(name)
            st.sidebar.caption(meta["description"])
            guess_date, guess_value = meta["date_col"], meta["value_col"]
        else:
            file = st.sidebar.file_uploader("CSV file", type=["csv"])
            if file is None:
                return None
            name = file.name
            raw = data_loader.read_csv(file)
            guess_date = data_loader.guess_date_column(raw)
            if guess_date is None:
                st.sidebar.error("No column in this file looks like dates. "
                                 "A time series needs a date/time column.")
                return None
            guess_value = data_loader.guess_value_column(raw, exclude=guess_date)
    except data_loader.DataError as e:
        st.sidebar.error(str(e))
        return None

    cols = list(raw.columns)
    date_col = st.sidebar.selectbox("Date column", cols,
                                    index=cols.index(guess_date) if guess_date in cols else 0)
    value_col = st.sidebar.selectbox("Value column", cols,
                                     index=cols.index(guess_value) if guess_value in cols else min(1, len(cols) - 1))
    return raw, date_col, value_col, name


# ---------------------------------------------------------------------------
# 2-4. Forecast settings and models
# ---------------------------------------------------------------------------
def settings_section() -> None:
    """Frequency, horizon and backtest settings."""
    st.sidebar.header("2. Forecast settings")
    st.sidebar.selectbox("Frequency", list(FREQUENCIES), key="freq_label",
                         on_change=lambda: _apply_frequency_defaults(st.session_state.freq_label),
                         help="Data is resampled to this frequency (averaging if needed). "
                              "Auto-detected when data is loaded.")
    st.sidebar.number_input("Season length", min_value=1, max_value=400, key="season_length",
                            help="Periods per seasonal cycle, e.g. 12 for monthly data.")
    st.sidebar.number_input("Forecast horizon", min_value=1, max_value=400, key="horizon",
                            help="How many periods ahead to forecast.")
    st.sidebar.number_input("Backtest windows", min_value=1, max_value=10, key="n_windows",
                            help="Number of rolling windows (each `horizon` long) used to score models.")


def models_section() -> None:
    """Model selection from each Nixtla library, plus their settings."""
    st.sidebar.header("3. Models")
    st.sidebar.multiselect("statsforecast", STATS_MODELS, key="stats_models")
    st.sidebar.multiselect("mlforecast", ML_MODELS, key="ml_models")
    st.sidebar.multiselect("neuralforecast", NEURAL_MODELS, key="neural_models")

    with st.sidebar.expander("ML settings (mlforecast)"):
        st.text_input("Lags", key="ml_lags", help="Comma-separated, e.g. 1, 12")
        st.checkbox("Difference the target (helps with trends)", key="ml_difference")
    with st.sidebar.expander("Neural settings (neuralforecast)"):
        st.number_input("Input size (lookback)", min_value=1, max_value=1000, key="nn_input_size")
        st.number_input("Max training steps", min_value=10, max_value=5000, step=50, key="nn_max_steps")

    st.sidebar.header("4. Ranking")
    st.sidebar.selectbox("Rank models by", METRICS, key="rank_metric")


# ---------------------------------------------------------------------------
# 5. Save / load config
# ---------------------------------------------------------------------------
def _load_uploaded_config() -> None:
    """Callback: read the uploaded JSON and push its values into session_state."""
    file = st.session_state.get("config_upload")
    if file is None:
        return
    try:
        config, warnings = config_io.from_json(file.getvalue())
    except ValueError as e:
        st.session_state._config_message = ("error", f"Could not load config: {e}")
        return
    st.session_state.update(config)
    msg = "Config loaded." + (" " + " ".join(warnings) if warnings else "")
    st.session_state._config_message = ("warning" if warnings else "success", msg)


def config_file_section() -> None:
    """Download the current settings as JSON, or upload a saved JSON config."""
    st.sidebar.header("5. Save / load config")
    st.sidebar.download_button("Save config (JSON)", data=config_io.to_json(current_config()),
                               file_name="forecast_config.json", mime="application/json",
                               width="stretch")
    st.sidebar.file_uploader("Load config (JSON)", type=["json"], key="config_upload",
                             on_change=_load_uploaded_config)
    message = st.session_state.pop("_config_message", None)
    if message:
        getattr(st.sidebar, message[0])(message[1])
