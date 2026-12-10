"""
Results tab: leaderboard, error spread across folds, model comparison,
forecasts with overlaid interval types, interval coverage, downloads.
"""

import pandas as pd
import streamlit as st

from src import evaluation, intervals, plots
from src.settings import ID_COL, METRICS, MODES
from ui.eda_tab import series_picker

TOP_N = 3


def score(results: dict) -> dict:
    """Add metrics, leaderboard and coverage to a fresh pipeline result."""
    cfg, df, cv = results["config"], results["df"], results["cv"]
    per_fold = evaluation.metrics_per_fold(cv, df, cfg["season_length"], cfg["horizon"])
    results["per_fold"] = per_fold
    results["leaderboard"] = evaluation.leaderboard(per_fold, cfg["rank_metric"], results.get("benchmark"))
    results["coverage"] = intervals.coverage_table(cv, cfg["levels"])
    return results


def best(results: dict, mode: str | None = None) -> tuple[str, str]:
    board = results["leaderboard"]
    if mode:
        board = board[board["mode"] == mode]
    row = board.iloc[0]
    return row["model"], row["mode"]


def _label(model: str, mode: str) -> str:
    return f"{model} | {MODES[mode].split(' ')[0]}"


def render(results: dict) -> None:
    cfg, df, cv, fc = results["config"], results["df"], results["cv"], results["forecast"]
    board, levels = results["leaderboard"], sorted(cfg["levels"])
    for lib, msg in results["errors"].items():
        st.warning(f"**{lib}** failed and was skipped: {msg}")

    model, mode = best(results)
    metric = cfg["rank_metric"]
    row = board.iloc[0]
    bench_note = ""
    if results.get("benchmark") and row["model"] != results["benchmark"]:
        bench = board[(board["model"] == results["benchmark"]) & (board["mode"] == mode)]
        if not bench.empty:
            gain = (1 - row[metric] / bench[metric].iloc[0]) * 100
            bench_note = f", {gain:.0f}% better than the seasonal naive benchmark" if gain > 0 else \
                         f", {-gain:.0f}% worse than the seasonal naive benchmark"
    st.success(f"Best: **{model}** with **{MODES[mode]}**: {metric} = {row[metric]:,.3f}{bench_note}.")

    st.subheader("Leaderboard")
    modes_present = [m for m in MODES if m in set(board["mode"])]
    shown = st.multiselect("Strategies", modes_present, default=modes_present, format_func=MODES.get, key="lb_modes")
    view = board[board["mode"].isin(shown)].copy()
    view["mode"] = view["mode"].map(MODES)
    fmt = {m: "{:,.3f}" for m in METRICS + [f"{metric} std"]}
    st.dataframe(view.style.format(fmt, na_rep="-"), width="stretch", hide_index=True)
    st.caption(f"Averaged over {int(board['folds'].max())} backtest folds"
               + (f" and {df[ID_COL].nunique()} series" if df[ID_COL].nunique() > 1 else "")
               + f". '{metric} std' is the spread across folds. Lower is better for every metric. "
               "One-step results are an easy test: they use the real value of every previous period.")

    st.subheader("Spread of errors across folds")
    order = [_label(m, md) for m, md in zip(board["model"], board["mode"]) if md in shown]
    st.plotly_chart(plots.error_spread_figure(results["per_fold"][results["per_fold"]["mode"].isin(shown)],
                                              metric, order), width="stretch")

    uid = series_picker(df, "res_series")
    st.subheader("Forecasts with prediction intervals")
    _forecast_section(results, uid, levels)

    st.subheader("Backtest: each model against the actual values")
    mode_bt = st.selectbox("Strategy", modes_present, format_func=MODES.get, key="bt_mode")
    ranked = board[board["mode"] == mode_bt]["model"].tolist()
    st.plotly_chart(plots.comparison_figure(df, cv, ranked[:TOP_N], mode_bt, uid), width="stretch")
    bands = st.multiselect("Intervals to overlay", ["model", "conformal"], default=["conformal"], key="bt_bands")
    tabs = st.tabs(ranked)
    for i, (tab, name) in enumerate(zip(tabs, ranked)):
        with tab:
            r = board[(board["model"] == name) & (board["mode"] == mode_bt)].iloc[0]
            cols = st.columns(len(METRICS))
            for col, m in zip(cols, METRICS):
                col.metric(m, "-" if pd.isna(r[m]) else f"{r[m]:,.3f}")
            st.plotly_chart(plots.backtest_figure(df, cv, name, mode_bt, uid, bands, levels, plots.color(i)),
                            width="stretch")

    st.subheader("Prediction-interval coverage")
    cov = results["coverage"]
    if cov.drop(columns=["model", "mode"]).dropna(how="all").empty:
        st.info("No intervals were computed (turn them on in Model > Prediction intervals).")
    else:
        st.plotly_chart(plots.coverage_figure(cov, levels), width="stretch")
        st.dataframe(cov.assign(mode=cov["mode"].map(MODES)).style.format(precision=1, na_rep="-"),
                     width="stretch", hide_index=True)
        st.caption("A good interval's coverage is close to its level (e.g. ~80% inside the 80% band). Much lower "
                   "= overconfident; much higher = too wide. With few windows these numbers are noisy.")

    if "timings" in results and not results["timings"].empty:
        with st.expander("Run time by library and strategy"):
            st.dataframe(results["timings"].style.format({"seconds": "{:.1f}"}), hide_index=True)

    st.subheader("Downloads")
    c = st.columns(4)
    c[0].download_button("Leaderboard CSV", board.to_csv(index=False), "leaderboard.csv", "text/csv")
    c[1].download_button("Backtest CSV", cv.to_csv(index=False), "backtest.csv", "text/csv")
    if fc is not None:
        c[2].download_button("Forecast CSV", fc.to_csv(index=False), "forecast.csv", "text/csv")
    c[3].download_button("Metrics per fold CSV", results["per_fold"].to_csv(index=False), "metrics_per_fold.csv", "text/csv")


def _forecast_section(results: dict, uid: str, levels: list[int]) -> None:
    fc, df, board = results["forecast"], results["df"], results["leaderboard"]
    if fc is None or fc.empty:
        st.info("No future forecast was produced.")
        return
    modes = [m for m in MODES if m in set(fc["mode"])]
    model, best_mode = best(results)
    default_mode = best_mode if best_mode != "one_step" or len(modes) == 1 else next(m for m in modes if m != "one_step")
    c = st.columns([1.2, 2.5, 1.3])
    mode = c[0].selectbox("Strategy", modes, index=modes.index(default_mode), format_func=MODES.get, key="fc_mode")
    ranked = board[board["mode"] == mode]["model"].tolist()
    picked = c[1].multiselect("Models", ranked, default=ranked[:1], key=f"fc_models_{mode}")
    bands = c[2].multiselect("Overlay", ["model", "conformal", "seed range"], default=["model", "conformal"],
                             key="fc_bands", help="Model-based = filled bands; conformal = dashed lines; "
                                                  "seed range = dotted (networks trained with several seeds).")
    shown_levels = st.multiselect("Levels", levels, default=levels, key="fc_levels")
    hist = st.slider("History to show (periods)", 12, int(df.groupby(ID_COL).size().max()),
                     value=min(int(df.groupby(ID_COL).size().max()), max(4 * results["config"]["horizon"], 48)),
                     key="fc_hist")
    if mode == "one_step":
        st.caption("One-step mode can only forecast the next period (the real value after that isn't known yet).")
    st.plotly_chart(plots.forecast_figure(df, fc, picked, mode, uid, [b for b in bands if b != "seed range"],
                                          shown_levels, "seed range" in bands, hist), width="stretch")
    table = fc[(fc[ID_COL] == uid) & (fc["mode"] == mode) & (fc["model"].isin(picked))]
    keep = ["ds", "model", "yhat"] + [c for c in table.columns if c.startswith(("lo_", "hi_", "conf_", "seed_"))]
    table = table[keep].dropna(axis=1, how="all").sort_values(["model", "ds"])
    with st.expander("Forecast table"):
        st.dataframe(table.style.format(precision=2), width="stretch", hide_index=True)
