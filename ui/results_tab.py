"""
Results tab: leaderboard, error spread across folds, model comparison,
forecasts with overlaid interval types, interval coverage, downloads.
"""

import pandas as pd
import streamlit as st

from src import evaluation, intervals, plots
from src.settings import ID_COL, METRICS, MODES
from ui import charts, plain_english
from ui.eda_tab import series_picker
from ui.tooltips import TIPS

TOP_N = 3


def score(results: dict) -> dict:
    """Add metrics, leaderboard and coverage to a fresh pipeline result."""
    cfg, df, cv = results["config"], results["df"], results["cv"]
    per_fold = evaluation.metrics_per_fold(cv, df, cfg["season_length"], cfg["horizon"])
    results["per_fold"] = per_fold
    results["leaderboard"] = evaluation.leaderboard(per_fold, cfg["rank_metric"], results.get("benchmark"))
    results["coverage"] = intervals.coverage_table(cv, cfg["levels"])
    return results


def best_row(results: dict, mode: str | None = None) -> pd.Series:
    """
    The best leaderboard row. Without a mode, only multi-period strategies compete
    (multi-step and multi-output score the same h-step-ahead test, so they are
    comparable); one step is used only if it is the only strategy that ran.
    """
    board = results["leaderboard"]
    if mode:
        board = board[board["mode"] == mode]
    else:
        multi = board[board["mode"] != "one_step"]
        board = multi if not multi.empty else board
    return board.sort_values(results["config"]["rank_metric"], na_position="last").iloc[0]


def best(results: dict, mode: str | None = None) -> tuple[str, str]:
    row = best_row(results, mode)
    return row["model"], row["mode"]


def _label(model: str, mode: str) -> str:
    return f"{model} | {MODES[mode].split(' ')[0]}"


def render(results: dict) -> None:
    cfg, df, cv, fc = results["config"], results["df"], results["cv"], results["forecast"]
    board, levels = results["leaderboard"], sorted(cfg["levels"])
    for lib, msg in results["errors"].items():
        st.warning(f"**{lib}** failed and was skipped: {msg}")

    row = best_row(results)
    model, mode = row["model"], row["mode"]
    metric = cfg["rank_metric"]
    bench_note = ""
    if results.get("benchmark") and row["model"] != results["benchmark"]:
        bench = board[(board["model"] == results["benchmark"]) & (board["mode"] == mode)]
        if not bench.empty:
            gain = (1 - row[metric] / bench[metric].iloc[0]) * 100
            bench_note = f", {gain:.0f}% better than the seasonal naive benchmark" if gain > 0 else \
                         f", {-gain:.0f}% worse than the seasonal naive benchmark"
    st.success(f"Best: **{model}** with **{MODES[mode]}**: {metric} = {row[metric]:,.3f}{bench_note}.", icon="🏆")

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
               "Models are ranked within each strategy, and the 🏆 best is picked from the multi-period "
               "strategies only: one-step results are an easy test (they use the real value of every previous "
               "period), so they are not comparable with an h-period forecast. "
               + ("Networks are trained once, before the first window; statsforecast and mlforecast models are "
                  "retrained at every window." if cfg["refit"] else
                  "Every model is trained once, before the first window, then slides forward."))
    if df[ID_COL].nunique() > 1:
        _per_series(results, shown, metric)
    plain_english.button("leaderboard", "the model leaderboard from the backtest",
                         _leaderboard_text(results, view, metric, bench_note))

    st.subheader("Spread of errors across folds")
    order = [_label(m, md) for m, md in zip(board["model"], board["mode"]) if md in shown]
    charts.show(plots.error_spread_figure(results["per_fold"][results["per_fold"]["mode"].isin(shown)], metric, order))
    st.caption(charts.ZOOM_HINT)

    uid = series_picker(df, "res_series")
    st.subheader("Forecasts with prediction intervals")
    _forecast_section(results, uid, levels)

    st.subheader("Backtest: each model against the actual values")
    mode_bt = st.selectbox("Strategy", modes_present, format_func=MODES.get, key="bt_mode")
    ranked = board[board["mode"] == mode_bt]["model"].tolist()
    charts.show(plots.comparison_figure(df, cv, ranked[:TOP_N], mode_bt, uid))
    bands = st.multiselect("Intervals to overlay", ["model", "conformal"], default=["conformal"], key="bt_bands")
    tabs = st.tabs(ranked)
    for i, (tab, name) in enumerate(zip(tabs, ranked)):
        with tab:
            r = board[(board["model"] == name) & (board["mode"] == mode_bt)].iloc[0]
            cols = st.columns(len(METRICS))
            for col, m in zip(cols, METRICS):
                col.metric(m, "-" if pd.isna(r[m]) else f"{r[m]:,.3f}")
            charts.show(plots.backtest_figure(df, cv, name, mode_bt, uid, bands, levels, plots.color(i),
                                              line_dash=plots.dash(i)))

    st.subheader("Prediction-interval coverage")
    cov = results["coverage"]
    if cov.drop(columns=["model", "mode"]).dropna(how="all").empty:
        st.info("No intervals were computed (turn them on in Model > Prediction intervals).")
    else:
        charts.show(plots.coverage_figure(cov, levels))
        st.dataframe(cov.assign(mode=cov["mode"].map(MODES)).style.format(precision=1, na_rep="-"),
                     width="stretch", hide_index=True)
        st.caption("A good interval's coverage is close to its level (e.g. ~80% inside the 80% band). Much lower "
                   "= overconfident; much higher = too wide. With few windows these numbers are noisy. "
                   "'conformal errors per step' = how many past errors each backtest band was built from "
                   "(leaving out its own window).")
        _few_errors_warning(cov.get("conformal errors per step"), levels, "backtest")
        plain_english.button("coverage", "prediction-interval coverage: how often the real value landed "
                             "inside each forecast range during the backtest",
                             "Promised levels (%): " + ", ".join(map(str, levels)) + "\n\n"
                             + cov.assign(mode=cov["mode"].map(MODES)).round(1).to_markdown(index=False))

    if "timings" in results and not results["timings"].empty:
        with st.expander("Run time by library and strategy"):
            st.dataframe(results["timings"].style.format({"seconds": "{:.1f}"}), hide_index=True)

    st.subheader("Downloads")
    c = st.columns(4)
    c[0].download_button("Leaderboard CSV", board.to_csv(index=False), "leaderboard.csv", "text/csv",
                         help=TIPS["dl_leaderboard"])
    c[1].download_button("Backtest CSV", cv.to_csv(index=False), "backtest.csv", "text/csv", help=TIPS["dl_backtest"])
    if fc is not None:
        c[2].download_button("Forecast CSV", fc.to_csv(index=False), "forecast.csv", "text/csv",
                             help=TIPS["dl_forecast"])
    c[3].download_button("Metrics per fold CSV", results["per_fold"].to_csv(index=False), "metrics_per_fold.csv",
                         "text/csv", help=TIPS["dl_per_fold"])


def _leaderboard_text(results: dict, view: pd.DataFrame, metric: str, bench_note: str) -> str:
    """The leaderboard as text for the plain-English button."""
    df, cfg = results["df"], results["config"]
    model, mode = best(results)
    y = df["y"]
    return (f"Forecasting {cfg['horizon']} {cfg['freq_label'].lower()} periods ahead. The data's values range "
            f"{y.min():,.2f} to {y.max():,.2f} (mean {y.mean():,.2f}). Models are ranked by {metric} "
            f"(lower is better) averaged over {int(results['leaderboard']['folds'].max())} backtest windows. "
            f"Best: {model} with {MODES[mode]}{bench_note}. MASE below 1 means better than simply repeating "
            f"last season. Top of the leaderboard:\n\n" + view.head(8).round(3).to_markdown(index=False))


SCALE_DEPENDENT = {"RMSE", "MAE"}  # in the data's units, so not comparable across series


def _per_series(results: dict, shown: list[str], metric: str) -> None:
    """Many series: warn about scale-dependent ranking and show each series' own scores."""
    if metric in SCALE_DEPENDENT:
        st.warning(f"{metric} is in the data's own units, so averaging it across series of different sizes lets "
                   f"the biggest series decide the ranking (a model can be best on a small series and still rank "
                   "last). Rank by MASE (Run tab) to give every series an equal say.", icon="⚠️")
    pf = results["per_fold"][results["per_fold"]["mode"].isin(shown)]
    table = pf.groupby(["mode", "model", ID_COL])[metric].mean().unstack(ID_COL).reset_index()
    table["mode"] = table["mode"].map(MODES)
    with st.expander(f"{metric} for each series separately"):
        st.dataframe(table.style.format(precision=3, na_rep="-"), width="stretch", hide_index=True)
        st.caption("The leaderboard averages these columns. With a scale-free metric (MASE) each series counts "
                   "equally; with RMSE or MAE the series with the biggest values dominates.")


def _few_errors_warning(counts: pd.Series | None, levels: list[int], where: str) -> None:
    """Warn when conformal bands were built from too few past errors to reach their level."""
    if counts is None or counts.dropna().empty:
        return
    n = int(counts.dropna().min())
    short = [lv for lv in sorted(levels) if n < intervals.errors_needed(lv)]
    if not short:
        return
    needs = ", ".join(f"{lv}% needs {intervals.errors_needed(lv)}" for lv in short)
    st.warning(f"Conformal {where} bands for {', '.join(f'{lv}%' for lv in short)} are built from only {n} past "
               f"error{'s' if n != 1 else ''} per step ({needs}). With so few, the band is roughly 'the biggest miss "
               "seen so far' and can't honestly promise that level. Add backtest windows in the Run tab "
               "(the Robust preset uses 10) for trustworthy bands.", icon="⚠️")


def _forecast_section(results: dict, uid: str, levels: list[int]) -> None:
    fc, df, board = results["forecast"], results["df"], results["leaderboard"]
    if fc is None or fc.empty:
        st.info("No future forecast was produced.")
        return
    modes = [m for m in MODES if m in set(fc["mode"])]
    _, best_mode = best(results)
    default_mode = best_mode if best_mode in modes else modes[0]
    c = st.columns([1.2, 2.5, 1.3])
    mode = c[0].selectbox("Strategy", modes, index=modes.index(default_mode), format_func=MODES.get, key="fc_mode")
    ranked = board[board["mode"] == mode]["model"].tolist()
    picked = c[1].multiselect("Models", ranked, default=ranked[:1], key=f"fc_models_{mode}")
    bands = c[2].multiselect("Overlay", ["model", "conformal", "seed range"], default=["model", "conformal"],
                             key="fc_bands", help="Model-based = soft shading in the model's color; conformal = paler "
                                                  "shading; seed range = faint band with a dotted edge (networks "
                                                  "trained with several seeds).")
    shown_levels = st.multiselect("Levels", levels, default=levels, key="fc_levels")
    hist = st.slider("History to show (periods)", 12, int(df.groupby(ID_COL).size().max()),
                     value=min(int(df.groupby(ID_COL).size().max()), max(4 * results["config"]["horizon"], 48)),
                     key="fc_hist")
    if mode == "one_step":
        st.caption("One-step mode can only forecast the next period (the real value after that isn't known yet).")
    charts.show(plots.forecast_figure(df, fc, picked, mode, uid, [b for b in bands if b != "seed range"],
                                      shown_levels, "seed range" in bands, hist))
    table = fc[(fc[ID_COL] == uid) & (fc["mode"] == mode) & (fc["model"].isin(picked))]
    if "conformal" in bands:
        _few_errors_warning(table.get(intervals.N_COL), shown_levels, "forecast")
    keep = ["ds", "model", "yhat"] + [c for c in table.columns if c.startswith(("lo_", "hi_", "conf_", "seed_"))]
    table = table[keep].dropna(axis=1, how="all").sort_values(["model", "ds"])
    with st.expander("Forecast table"):
        st.dataframe(table.style.format(precision=2), width="stretch", hide_index=True)
