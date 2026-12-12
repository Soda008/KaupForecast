"""
KaupForecast: Nixtla forecasting app (Streamlit entry point).

Run locally:  streamlit run app.py

This file only wires the pieces together:
    start screen (first visit) or top bar (data) -> preprocessing -> tabs:
    Data & EDA · Model · Run · Results · Diagnostics · AI Assistant · Report · Learn
All modeling logic lives in src/; every tab is one module in ui/.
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

from src import ai, preprocessing  # noqa: E402
from src.data_loader import DataError  # noqa: E402
from ui import (assistant_tab, brand, data_source, diagnostics_tab, eda_tab, learn_tab,  # noqa: E402
                model_tab, report_tab, results_tab, run_tab, start_screen, state, summary, topbar)
from ui.tooltips import TIPS  # noqa: E402

warnings.filterwarnings("ignore")  # library deprecation chatter clutters the console

st.set_page_config(page_title="KaupForecast", page_icon=str(brand.ICON), layout="wide",
                   initial_sidebar_state="collapsed")

TABS = ["📊 Data & EDA", "⚙️ Model", "▶️ Run", "🏆 Results", "🩺 Diagnostics", "🤖 AI Assistant",
        "🖨️ Report", "📚 Learn"]


@st.cache_data(show_spinner=False)
def prepare(raw, date_col, value_col, id_col, exog_cols, freq_label):
    """Clean, then resample to the chosen frequency. Cached: only reruns when inputs change."""
    df, notes = preprocessing.to_nixtla_format(raw, date_col, value_col, id_col, list(exog_cols))
    inferred = preprocessing.infer_frequency_label(df["ds"])
    if freq_label is None:
        return df, notes, inferred
    df, more = preprocessing.resample_to_frequency(df, freq_label)
    return df, notes + more, inferred


def load_data(dataset: dict | None, panel):
    """
    Clean the data, auto-select its frequency (before the frequency widget is
    drawn), draw the frequency widgets (in the Columns pop-out), then resample.
    """
    if dataset is None:
        return None, []
    args = (dataset["raw"], dataset["date_col"], dataset["value_col"], dataset["id_col"],
            tuple(st.session_state.exog_cols))
    try:
        cleaned, _, inferred = prepare(*args, None)
    except DataError as e:
        topbar.frequency_section(panel)
        st.error(f"Data problem: {e}")
        return None, []
    signature = f"{dataset['name']}|{dataset['date_col']}|{dataset['value_col']}|{dataset['id_col']}"
    state.sync_with_data(signature, inferred, cleaned["unique_id"].nunique())
    topbar.frequency_section(panel)
    try:
        df, notes, _ = prepare(*args, st.session_state.freq_label)
        return df, notes
    except DataError as e:
        st.error(f"Data problem: {e}")
        return None, []


def main() -> None:
    state.init_state()
    brand.apply()
    brand.header()
    st.caption("Compare statistical (**statsforecast**), machine-learning (**mlforecast**) and deep-learning "
               "(**neuralforecast**) models with honest rolling-origin backtests, three horizon strategies, "
               "prediction intervals and an AI explanation.")

    if data_source.chosen() is None:
        if not data_source.returning():
            start_screen.render()
            return
        data_source.choose_sample(data_source.FIRST_SAMPLE)
    bar = topbar.render()
    dataset, panel = bar["dataset"], bar["columns"]
    df, notes = load_data(dataset, panel)
    if dataset is not None:
        topbar.raw_preview(dataset["raw"], panel)

    tabs = st.tabs(TABS)
    # The Model tab's widgets must exist before the config is read, so it is drawn first.
    with tabs[1]:
        model_tab.render(dataset)
    config, models = state.current_config(), state.model_list()

    results = st.session_state.get("results")
    if results and (results["config"] != config or results["models"] != models):
        stale = True
    else:
        stale = False

    eda = {}
    with tabs[0]:
        if df is None:
            st.info("Choose a dataset or upload a CSV in the bar above (a date column and a numeric column; "
                    "optionally a series-id column for many series).")
        else:
            eda = eda_tab.render(df, notes, config)
            config = state.current_config()  # transform widgets live in this tab

    with tabs[2]:
        run_tab.settings()
        config = state.current_config()
        if df is not None:
            problem = run_tab.validate(df, config, models)
            st.caption("Work: " + run_tab.work_summary(config, models))
            if problem:
                st.error(problem)
            elif st.button("Run backtest + forecast", type="primary", help=TIPS["run"]):
                fresh = run_tab.run(df, config, models)
                if fresh is not None:
                    fresh.update(config=config, models=models, df=df)
                    st.session_state.results = results_tab.score(fresh)
                    st.session_state.pop("narrative", None)
                    st.session_state.pop("report_file", None)
                    results, stale = st.session_state.results, False
                    st.success("Done. See the Results tab.")
        else:
            st.info("Load data first.")
        if stale:
            st.caption("Settings changed since the last run. Click Run to update the results.")

    if results and df is not None and results["df"].shape != df.shape:
        results = None  # data changed (e.g. a different frequency)

    with tabs[3]:
        if results:
            if stale:
                st.caption("⚠️ Settings changed since these results were computed.")
            results_tab.render(results)
        else:
            st.info("Run the models (Run tab) to see the leaderboard and forecasts.")
    with tabs[4]:
        if results:
            diagnostics_tab.render(results)
        else:
            st.info("Run the models first.")
    with tabs[5]:
        context = ""
        if df is not None:
            run_config = results["config"] if results else config
            run_models = results["models"] if results else models
            context = ai.results_context(summary.ai_summary(results, df, dataset, run_config, run_models, eda))
        assistant_tab.render(context, bool(results))
    with tabs[6]:
        if df is None:
            st.info("Load data first.")
        else:
            report_tab.render(results, df, dataset, results["config"] if results else config,
                              results["models"] if results else models, eda, notes)
    with tabs[7]:
        learn_tab.render()

    # Last, so the saved settings and the hint reflect a run that just finished.
    topbar.finish(bar, state.current_config(), models, df is not None, bool(st.session_state.get("results")))


main()
