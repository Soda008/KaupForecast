"""
Nixtla Forecasting App (Streamlit entry point).

Run locally:  streamlit run app.py

This file only wires the pieces together:
    sidebar (ui/sidebar.py) -> preprocessing (src/preprocessing.py)
    -> backtest + forecast (src/pipeline.py) -> metrics (src/evaluation.py)
    -> display (ui/results.py)
"""

import subprocess
import sys
import warnings

import streamlit as st

# Pressing "Run" in an editor runs `python app.py`, which can't show a Streamlit
# app. In that case only, relaunch with `streamlit run`. Under Streamlit
# (locally or on Streamlit Cloud) the runtime exists and this is skipped.
if __name__ == "__main__" and not st.runtime.exists():
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

from src import evaluation, features, pipeline, preprocessing
from src.data_loader import DataError
from ui import results as results_ui
from ui import sidebar

warnings.filterwarnings("ignore")  # library deprecation chatter clutters the console

st.set_page_config(page_title="Nixtla Forecasting App", layout="wide")


def prepare_data(selection):
    """Clean the selected columns and resample to the chosen frequency."""
    raw, date_col, value_col, name = selection
    df, notes = preprocessing.to_nixtla_format(raw, date_col, value_col)
    inferred = preprocessing.infer_frequency_label(df["ds"])
    sidebar.sync_frequency_with_data(f"{name}|{date_col}|{value_col}", inferred)
    return df, notes


def run_models(df, config) -> dict | None:
    """Validate settings, run backtest + future forecast, and score the models."""
    try:
        lags = features.parse_lags(config["ml_lags"]) if config["ml_models"] else [1]
        preprocessing.check_enough_data(len(df), config, max(lags))
    except (ValueError, DataError) as e:
        st.error(str(e))
        return None

    with st.spinner("Backtesting models (neural models can take a minute)..."):
        cv, errors = pipeline.run_backtest(df, config)
    if cv is None:
        results_ui.show_errors(errors)
        st.error("No model finished the backtest.")
        return None

    with st.spinner("Refitting on all data and forecasting the future..."):
        fc, fc_errors = pipeline.run_forecast(df, config)
    errors.update({f"{lib} (future forecast)": msg for lib, msg in fc_errors.items()})

    models = pipeline.model_columns(cv)
    per_window = evaluation.metrics_per_window(cv, models)
    return {
        "df": df, "cv": cv, "forecast": fc, "errors": errors, "config": config,
        "per_window": per_window,
        "leaderboard": evaluation.leaderboard(per_window, config["rank_metric"]),
    }


def main() -> None:
    sidebar.init_state()
    st.title("Nixtla Forecasting App")
    st.write("Compare statistical (**statsforecast**), machine learning (**mlforecast**) and "
             "deep learning (**neuralforecast**) models with rolling-window backtests.")

    selection = sidebar.data_section()
    df = notes = None
    if selection is not None:
        try:
            df, notes = prepare_data(selection)
        except DataError as e:
            st.error(f"Data problem: {e}")

    sidebar.settings_section()
    sidebar.models_section()
    sidebar.config_file_section()

    if df is None:
        st.info("Choose a sample dataset or upload a CSV with a date column and a numeric column.")
        return

    config = sidebar.current_config()
    try:
        df, resample_notes = preprocessing.resample_to_frequency(df, config["freq_label"])
    except DataError as e:
        st.error(f"Data problem: {e}")
        return
    results_ui.show_data_overview(df, config["freq_label"], notes + resample_notes)

    st.header("Run")
    n_models = len(config["stats_models"]) + len(config["ml_models"]) + len(config["neural_models"])
    if n_models == 0:
        st.warning("Select at least one model in the sidebar.")
    elif st.button(f"Run backtest + forecast ({n_models} models)", type="primary"):
        st.session_state.results = run_models(df, config)

    if st.session_state.get("results"):
        if st.session_state.results["config"] != config:
            st.caption("Settings changed since the last run. Click Run to update the results.")
        results_ui.show_results(st.session_state.results)


main()
