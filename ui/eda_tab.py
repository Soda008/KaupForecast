"""
Data & EDA tab: overview, decomposition, seasonal plot, ACF/PACF,
stationarity tests, and the transformation controls with a before/after view.
"""

import pandas as pd
import streamlit as st

from src import diagnostics, plots, transforms
from src.data_loader import DataError
from src.settings import DATE_COL, ID_COL, TARGET_COL, TRANSFORMS
from ui import charts, plain_english
from ui.tooltips import TIPS

STATSMODELS = "https://www.statsmodels.org/stable/generated/statsmodels.tsa.{}.html"


@st.cache_data(show_spinner=False)
def _stl(values: tuple, period: int):
    return diagnostics.stl(pd.Series(values), period)


@st.cache_data(show_spinner=False)
def _tests(values: tuple):
    return diagnostics.stationarity(pd.Series(values))


@st.cache_data(show_spinner=False)
def _acf(values: tuple, nlags: int):
    return diagnostics.acf_pacf(pd.Series(values), nlags)


def series_picker(df: pd.DataFrame, key: str) -> str:
    uids = sorted(df[ID_COL].unique())
    if len(uids) == 1:
        return uids[0]
    return st.selectbox("Series", uids, key=key)


def render(df: pd.DataFrame, notes: list[str], config: dict) -> dict:
    """Draw the tab. Returns a small summary (used by the AI assistant and report)."""
    n_series = df[ID_COL].nunique()
    c = st.columns(5)
    c[0].metric("Series", n_series)
    c[1].metric("Periods per series", f"{df.groupby(ID_COL).size().min()}"
                + (f"-{df.groupby(ID_COL).size().max()}" if n_series > 1 else ""))
    c[2].metric("Frequency", config["freq_label"])
    c[3].metric("Start", df[DATE_COL].min().strftime("%Y-%m-%d"))
    c[4].metric("End", df[DATE_COL].max().strftime("%Y-%m-%d"))
    for note in notes:
        st.info(note)
    charts.show(plots.history_figure(df))
    st.caption(charts.ZOOM_HINT)
    with st.expander("View prepared data"):
        st.dataframe(df, width="stretch", height=250)

    st.subheader("Understand the data")
    uid = series_picker(df, "eda_series")
    part = df[df[ID_COL] == uid].reset_index(drop=True)
    y = tuple(part[TARGET_COL].round(10))
    m = config["season_length"]
    summary = {}

    left, right = st.columns(2)
    with left:
        decomp = _stl(y, m)
        if decomp is None:
            st.info(f"STL needs a season length of 2 or more and at least two full seasons ({2 * m + 1} periods).")
        else:
            charts.show(plots.stl_figure(decomp, part[DATE_COL]))
            s = diagnostics.strength(decomp)
            summary["strength"] = s
            st.caption(f"Strength of trend: **{s['trend']:.2f}**, seasonality: **{s['seasonal']:.2f}** "
                       "(0 = none, 1 = strong; FPP3 definition). "
                       f"[statsmodels STL]({STATSMODELS.format('seasonal.STL')})")
    with right:
        if m > 1 and len(part) >= 2 * m:
            charts.show(plots.seasonal_figure(part, m, config["freq_label"]))
        else:
            st.info("The seasonal plot needs a season length above 1 and two full seasons.")

    st.markdown("**Autocorrelation and stationarity**")
    nlags = st.slider("Lags to show", 6, 120, value=min(max(2 * m, 24), 120), key="eda_nlags")
    table = _acf(y, nlags)
    a, b = st.columns(2)
    charts.show(plots.acf_figure(table, "acf", "ACF (correlation with lag k)"), a)
    charts.show(plots.acf_figure(table, "pacf", "PACF (direct effect of lag k)"), b)
    st.caption("Bars outside the red lines (+/-1.96/sqrt(n)) are significant. Spikes at the season length "
               "suggest seasonal lags; a slowly decaying ACF suggests a trend (differencing may help).")
    tests = _tests(y)
    summary["tests"] = tests
    st.dataframe(pd.DataFrame([
        {"test": "ADF (null: non-stationary)", "statistic": tests["adf_stat"], "p-value": f"{tests['adf_p']:.4f}",
         "reading": "stationary" if tests["adf_p"] < 0.05 else "can't reject unit root"},
        {"test": "KPSS (null: stationary)", "statistic": tests["kpss_stat"],
         "p-value": diagnostics.format_kpss_p(tests["kpss_p"]),
         "reading": "non-stationary" if tests["kpss_p"] < 0.05 else "can't reject stationarity"},
    ]).style.format({"statistic": "{:.3f}"}), hide_index=True, width="stretch")
    st.success(f"**Verdict:** {tests['verdict']}", icon="🧪")
    st.caption(f"[ADF docs]({STATSMODELS.format('stattools.adfuller')}) · "
               f"[KPSS docs]({STATSMODELS.format('stattools.kpss')}) · "
               f"[how to read the two together (statsmodels guide)]({diagnostics.STATIONARITY_GUIDE}). "
               "KPSS p-values come from a table covering 0.01 to 0.10, so '≤ 0.01' and '≥ 0.10' are bounds.")
    plain_english.button("eda", "data checks: trend, seasonality, autocorrelation and stationarity tests",
                         _eda_text(df, uid, config, summary, table))

    _transform_section(df, uid)
    return summary


def _eda_text(df, uid, config, summary: dict, acf_table: pd.DataFrame) -> str:
    """The numbers on this tab, as text for the plain-English button."""
    part = df[df[ID_COL] == uid]
    t = summary["tests"]
    lines = [f"Series '{uid}': {len(part)} {config['freq_label'].lower()} values from "
             f"{part[DATE_COL].min():%Y-%m-%d} to {part[DATE_COL].max():%Y-%m-%d}, season length {config['season_length']}.",
             f"Values range from {part[TARGET_COL].min():,.2f} to {part[TARGET_COL].max():,.2f} "
             f"(mean {part[TARGET_COL].mean():,.2f})."]
    if "strength" in summary:
        s = summary["strength"]
        lines.append(f"STL strength of trend {s['trend']:.2f}, seasonality {s['seasonal']:.2f} (0 = none, 1 = strong).")
    big = acf_table[(acf_table["lag"] > 0) & (acf_table["acf"].abs() > acf_table["bound"])]["lag"].tolist()
    lines.append(f"Significant autocorrelation at lags: {big[:15] or 'none'}.")
    lines.append(f"ADF test p = {t['adf_p']:.4f} (null: non-stationary); KPSS test {diagnostics.kpss_p_text(t['kpss_p'])} "
                 f"(null: stationary; KPSS p-values are bounded to 0.01-0.10). Verdict: {t['verdict']}")
    return "\n".join(lines)


SCALER_LEAK = ("Network series scaler: during the backtest, neuralforecast computes this scaling (e.g. the mean "
               "and spread) from each **whole** series, including the test periods the backtest scores, so the "
               "networks get a small peek at the answers and their backtest scores look slightly better than they "
               "should. The final forecast is not affected (it only uses past data). For a fair comparison, leave "
               "this on 'none' and rely on each model's own scaler type, which only looks at its input window.")


def _transform_section(df: pd.DataFrame, uid: str) -> None:
    st.subheader("Transformations")
    st.caption("Applied before the data reaches any model and undone on every forecast, so all results "
               "are in the original units. mlforecast uses its own `Differences` target transform "
               "([docs](https://nixtlaverse.nixtla.io/mlforecast/target_transforms.html)); the other "
               "libraries get the differenced series. Networks also scale every input window "
               "(scaler type, set per model) and can scale each whole series (below).")
    c = st.columns(4)
    c[0].selectbox("Transform", TRANSFORMS, key="transform",
                   help="log / log1p / Box-Cox stabilise a variance that grows with the level. "
                        "log1p allows zeros; log and Box-Cox need positive values. The forecast, transformed back, "
                        "is the median rather than the mean (see the note below the chart).")
    c[1].checkbox("Box-Cox: estimate lambda", key="boxcox_auto", help=TIPS["boxcox_auto"],
                  disabled=st.session_state.transform != "boxcox")
    c[1].number_input("Box-Cox lambda", -2.0, 2.0, step=0.1, key="boxcox_lambda",
                      disabled=st.session_state.transform != "boxcox" or st.session_state.boxcox_auto)
    c[2].checkbox("First difference (y[t] - y[t-1])", key="diff_first", help="Removes a trend.")
    c[2].checkbox("Seasonal difference (y[t] - y[t-m])", key="diff_seasonal", help="Removes stable seasonality.")
    c[3].selectbox("Network series scaler", ["none", "standard", "robust", "robust-iqr", "minmax", "boxcox"],
                   key="nn_local_scaler",
                   help="neuralforecast `local_scaler_type`: scales each whole series before training.")
    if st.session_state.nn_local_scaler != "none":
        st.warning(SCALER_LEAK, icon="⚠️")
    cfg = {"transform": st.session_state.transform, "boxcox_auto": st.session_state.boxcox_auto,
           "boxcox_lambda": st.session_state.boxcox_lambda, "diff_first": st.session_state.diff_first,
           "diff_seasonal": st.session_state.diff_seasonal, "season_length": st.session_state.season_length}
    if cfg["transform"] == "none" and not (cfg["diff_first"] or cfg["diff_seasonal"]):
        return
    try:
        after = transforms.preview(df[[ID_COL, DATE_COL, TARGET_COL]], cfg)
    except DataError as e:
        st.error(str(e))
        return
    charts.show(plots.transform_figure(df, after, uid))
    if cfg["transform"] != "none":
        st.caption("Note: transforming back gives the **median** forecast, not the mean. The models forecast the "
                   "middle of the transformed scale, and undoing a log or Box-Cox keeps the middle in the middle "
                   "(so interval bounds transform back exactly) but pulls the average down a little. For data "
                   "with large swings the mean would be slightly higher. FPP3 calls the fix a "
                   "[bias adjustment](https://otexts.com/fpp3/ftransformations.html#bias-adjustments); it matters "
                   "when you sum forecasts (e.g. monthly into a yearly total), less so for MAE and MASE, which "
                   "already favour the median. In the backtest, an estimated Box-Cox lambda is fitted without "
                   "the test periods.")
    if cfg["diff_first"] or cfg["diff_seasonal"]:
        tests = _tests(tuple(after[after[ID_COL] == uid][TARGET_COL].round(10)))
        st.caption(f"After the transforms: ADF p = {tests['adf_p']:.4f}, KPSS "
                   f"{diagnostics.kpss_p_text(tests['kpss_p'])}. {tests['verdict']}")
        st.caption("Note: with differencing on, model-based intervals of statsforecast and neural models can't "
                   "be converted back (errors add up over steps), so only conformal intervals are shown for them.")
