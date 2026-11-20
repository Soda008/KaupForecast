"""
Main-area display: data overview and backtest/forecast results.
Only rendering lives here; all numbers come from src/.
"""

import pandas as pd
import streamlit as st

from src import plots
from src.settings import DATE_COL

TOP_N = 3  # how many models go in the comparison plot


def show_data_overview(df: pd.DataFrame, freq_label: str, notes: list[str]) -> None:
    """Summary numbers, cleaning notes, a plot and a peek at the table."""
    st.header("Data overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Periods", len(df))
    c2.metric("Frequency", freq_label)
    c3.metric("Start", df[DATE_COL].min().strftime("%Y-%m-%d"))
    c4.metric("End", df[DATE_COL].max().strftime("%Y-%m-%d"))
    for note in notes:
        st.info(note)
    st.plotly_chart(plots.history_figure(df), width="stretch")
    with st.expander("View prepared data"):
        st.dataframe(df, width="stretch", height=250)


def show_errors(errors: dict) -> None:
    """One warning per library that failed; the rest of the results still show."""
    for lib, message in errors.items():
        st.warning(f"**{lib}** failed and was skipped: {message}")


def show_results(results: dict) -> None:
    """Leaderboard, comparison plot, per-model plots and downloads."""
    df, cv, fc = results["df"], results["cv"], results["forecast"]
    board, per_window = results["leaderboard"], results["per_window"]
    config = results["config"]

    st.header("Backtest results")
    st.caption(f"{config['n_windows']} rolling windows x {config['horizon']} periods, "
               f"ranked by average {config['rank_metric']} (lower is better).")
    show_errors(results["errors"])

    best = board.iloc[0]
    st.success(f"Best model: **{best['model']}** "
               f"({config['rank_metric']} = {best[config['rank_metric']]:,.3f})")
    st.dataframe(board.style.format({m: "{:,.3f}" for m in ["RMSE", "MAE", "MAPE", "sMAPE"]}),
                 width="stretch", hide_index=True)
    with st.expander("Metrics for every window"):
        st.dataframe(per_window, width="stretch", hide_index=True)

    top_models = board["model"].head(TOP_N).tolist()
    st.subheader(f"Top {len(top_models)} models compared")
    st.plotly_chart(plots.comparison_figure(df, cv, fc, top_models), width="stretch")

    st.subheader("Each model: actual vs forecast")
    tabs = st.tabs(board["model"].tolist())
    for i, (tab, model) in enumerate(zip(tabs, board["model"])):
        with tab:
            row = board[board["model"] == model].iloc[0]
            cols = st.columns(4)
            for col, metric in zip(cols, ["RMSE", "MAE", "MAPE", "sMAPE"]):
                col.metric(metric, f"{row[metric]:,.3f}")
            color = plots.PALETTE[i % len(plots.PALETTE)]
            st.plotly_chart(plots.backtest_figure(df, cv, model, color), width="stretch")

    if fc is not None:
        st.header("Future forecast")
        st.plotly_chart(plots.future_figure(df, fc, board["model"].tolist()), width="stretch")
        st.dataframe(fc.drop(columns="unique_id"), width="stretch", hide_index=True)

    st.subheader("Downloads")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Leaderboard CSV", board.to_csv(index=False), "leaderboard.csv", "text/csv")
    c2.download_button("Backtest CSV", cv.to_csv(index=False), "backtest.csv", "text/csv")
    if fc is not None:
        c3.download_button("Forecast CSV", fc.to_csv(index=False), "forecast.csv", "text/csv")
