"""
Diagnostics tab: residual analysis of the backtest errors. Is anything left
to model?
"""

import streamlit as st

from src import diagnostics, plots
from src.settings import MODES
from ui import charts, plain_english
from ui.eda_tab import series_picker


def residual_check(results: dict, model: str, mode: str, uid: str) -> dict | None:
    res = diagnostics.residual_series(results["cv"], model, mode, uid)
    if len(res) < 4:
        return None
    lags = max(results["config"]["season_length"], 10)
    lb = diagnostics.ljung_box(res["residual"], lags)
    acf_table = diagnostics.acf_pacf(res["residual"], min(lags, len(res) // 2 - 1)) if len(res) >= 8 else None
    return {"residuals": res, "ljung_box": lb, "acf": acf_table,
            "mean": float(res["residual"].mean()), "std": float(res["residual"].std())}


def render(results: dict) -> None:
    board = results["leaderboard"]
    st.caption("Residual = actual - forecast in the backtest. Good residuals look like noise: centred on 0, "
               "no pattern over time, no significant autocorrelation (Ljung-Box p >= 0.05). "
               "One-step residuals are the classic choice; for multi-step strategies only the first step "
               "of each window is used when there are enough windows.")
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
    m[2].metric(f"Ljung-Box Q ({lb['lags']} lags)", "-" if lb["stat"] != lb["stat"] else f"{lb['stat']:.2f}")
    m[3].metric("Ljung-Box p-value", "-" if lb["p"] != lb["p"] else f"{lb['p']:.4f}")
    if lb["p"] != lb["p"]:  # NaN: too few residuals
        st.info(lb["verdict"], icon="ℹ️")
    elif lb["p"] >= 0.05:
        st.success(lb["verdict"], icon="✅")
    else:
        st.warning(lb["verdict"], icon="⚠️")
    st.caption("[Ljung-Box test (statsmodels)](https://www.statsmodels.org/stable/generated/"
               "statsmodels.stats.diagnostic.acorr_ljungbox.html). A mean far from 0 means the model is biased.")
    text = (f"Residual check for model {model} ({MODES[mode]}), series {uid}. Residual = actual minus forecast "
            f"in the backtest. Mean residual (bias) {check['mean']:,.3f}; residual standard deviation "
            f"{check['std']:,.3f}; Ljung-Box Q = {lb['stat']:.2f} over {lb['lags']} lags, p-value = {lb['p']:.4f}. "
            f"Verdict: {lb['verdict']}")
    plain_english.button("diag", "residual diagnostics of the backtest errors", text)
