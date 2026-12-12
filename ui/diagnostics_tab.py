"""
Diagnostics tab: residual analysis of the backtest errors. Is anything left
to model?
"""

import streamlit as st

from src import diagnostics, plots
from src.settings import MODES
from ui import charts, plain_english
from ui.eda_tab import series_picker


NO_ONE_STEP = ("No Ljung-Box test: it needs this model's one-step errors, and the One step strategy wasn't run. "
               "Errors of an h-step forecast are correlated with each other by design (one bad start carries "
               "through every step), so testing them would wrongly report 'structure left'. Tick One step in "
               "the Run tab to get the test.")


def residual_check(results: dict, model: str, mode: str, uid: str) -> dict | None:
    """
    Errors of the chosen strategy (plot, bias, spread) plus a Ljung-Box test and
    ACF on the same model's one-step errors (ljung_box is None if one step wasn't run).
    """
    res = diagnostics.residual_series(results["cv"], model, mode, uid)
    if len(res) < 4:
        return None
    season = results["config"]["season_length"]
    test = diagnostics.test_residuals(results["cv"], model, uid)
    lb = acf_table = None
    if test is not None:
        lb = diagnostics.ljung_box(test["residual"], season)
        if len(test) >= 8:
            acf_table = diagnostics.acf_pacf(test["residual"], min(max(season, 10), len(test) // 2 - 1))
    return {"residuals": res, "ljung_box": lb, "acf": acf_table, "n_test": 0 if test is None else len(test),
            "mean": float(res["residual"].mean()), "std": float(res["residual"].std())}


def render(results: dict) -> None:
    board = results["leaderboard"]
    st.caption("Residual = actual - forecast in the backtest. Good residuals look like noise: centred on 0, "
               "no pattern over time, no significant autocorrelation (Ljung-Box p >= 0.05). The chart over time "
               "shows the chosen strategy's errors; the autocorrelation (ACF) and the Ljung-Box test always use "
               "the model's one-step errors, the textbook choice, because h-step errors are correlated by design.")
    c = st.columns(3)
    modes = [m for m in MODES if m in set(board["mode"])]
    mode = c[0].selectbox("Strategy", modes, format_func=MODES.get, key="diag_mode")
    models = board[board["mode"] == mode]["model"].tolist()
    model = c[1].selectbox("Model", models, key="diag_model")
    with c[2]:
        uid = series_picker(results["df"], "diag_series")
    check = residual_check(results, model, mode, uid)
    if check is None:
        st.info("Too few backtest points for residual diagnostics. Use more windows or the one-step strategy.")
        return
    charts.show(plots.residual_figures(check["residuals"], check["acf"]))
    lb = check["ljung_box"]
    m = st.columns(4)
    m[0].metric("Mean residual (bias)", f"{check['mean']:,.3f}")
    m[1].metric("Residual std", f"{check['std']:,.3f}")
    if lb is None:
        m[2].metric("Ljung-Box Q", "-")
        m[3].metric("Ljung-Box p-value", "-")
        st.info(NO_ONE_STEP, icon="ℹ️")
    else:
        m[2].metric(f"Ljung-Box Q ({lb['lags']} lags)", "-" if lb["stat"] != lb["stat"] else f"{lb['stat']:.2f}")
        m[3].metric("Ljung-Box p-value", "-" if lb["p"] != lb["p"] else f"{lb['p']:.4f}")
        if lb["p"] != lb["p"]:  # NaN: too few residuals
            st.info(lb["verdict"], icon="ℹ️")
        elif lb["p"] >= 0.05:
            st.success(lb["verdict"], icon="✅")
        else:
            st.warning(lb["verdict"], icon="⚠️")
    st.caption(f"Ljung-Box on {check['n_test']} one-step errors, with lags = 10 (non-seasonal) or 2 x season "
               "length, capped at a fifth of the errors ([FPP3 5.4](https://otexts.com/fpp3/diagnostics.html), "
               "[statsmodels](https://www.statsmodels.org/stable/generated/"
               "statsmodels.stats.diagnostic.acorr_ljungbox.html)). A mean far from 0 means the model is biased.")
    test_txt = (NO_ONE_STEP if lb is None else
                f"Ljung-Box on the model's one-step errors: Q = {lb['stat']:.2f} over {lb['lags']} lags, "
                f"p-value = {lb['p']:.4f}. Verdict: {lb['verdict']}")
    text = (f"Residual check for model {model} ({MODES[mode]}), series {uid}. Residual = actual minus forecast "
            f"in the backtest. Mean residual (bias) {check['mean']:,.3f}; residual standard deviation "
            f"{check['std']:,.3f}. {test_txt}")
    plain_english.button("diag", "residual diagnostics of the backtest errors", text)
