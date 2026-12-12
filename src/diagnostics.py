"""
Statistics for the EDA and Diagnostics tabs (no Streamlit code here):

- STL decomposition (trend, season, remainder)
- ACF / PACF values with confidence bounds
- ADF and KPSS stationarity tests with a plain-language verdict
- Residual diagnostics: Ljung-Box test on backtest errors

Docs: https://www.statsmodels.org/stable/tsa.html
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def stl(y: pd.Series, period: int) -> pd.DataFrame | None:
    """Trend / seasonal / remainder. Needs at least two full seasons."""
    if period < 2 or len(y) < 2 * period + 1:
        return None
    res = STL(y.to_numpy(dtype=float), period=period, robust=True).fit()
    return pd.DataFrame({"observed": res.observed, "trend": res.trend,
                         "seasonal": res.seasonal, "remainder": res.resid})


def strength(decomp: pd.DataFrame) -> dict:
    """Strength of trend and seasonality (0 = none, 1 = strong), Hyndman & Athanasopoulos FPP3."""
    r = decomp["remainder"].var()
    return {
        "trend": max(0.0, 1 - r / (decomp["trend"] + decomp["remainder"]).var()),
        "seasonal": max(0.0, 1 - r / (decomp["seasonal"] + decomp["remainder"]).var()),
    }


def acf_pacf(y: pd.Series, nlags: int) -> pd.DataFrame:
    """ACF and PACF values; the 95% bound for 'significant' is +/- 1.96 / sqrt(n)."""
    y = y.dropna().to_numpy(dtype=float)
    nlags = int(min(nlags, len(y) // 2 - 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = acf(y, nlags=nlags, fft=True)
        p = pacf(y, nlags=nlags, method="ywm")
    return pd.DataFrame({"lag": np.arange(len(a)), "acf": a, "pacf": p, "bound": 1.96 / np.sqrt(len(y))})


def stationarity(y: pd.Series) -> dict:
    """
    ADF: null = unit root (non-stationary). p < 0.05 -> stationary.
    KPSS: null = stationary. p < 0.05 -> non-stationary.
    """
    y = y.dropna().to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, *_ = adfuller(y, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(y, regression="c", nlags="auto")
    adf_ok, kpss_ok = adf_p < 0.05, kpss_p >= 0.05
    if adf_ok and kpss_ok:
        verdict = "Both tests agree: the series looks stationary. Models can use it as is."
    elif not adf_ok and not kpss_ok:
        verdict = ("Both tests agree: the series is not stationary (it has a trend or a changing "
                   "level). Try differencing, or models that handle trend (ARIMA with d >= 1, ETS).")
    elif adf_ok and not kpss_ok:
        verdict = ("The tests disagree (ADF says stationary, KPSS says not): the series is probably "
                   "trend-stationary. Removing a trend or differencing once should help.")
    else:
        verdict = ("The tests disagree (ADF can't reject a unit root, KPSS can't reject stationarity): "
                   "the evidence is weak either way, often because the series is short.")
    return {"adf_stat": adf_stat, "adf_p": adf_p, "kpss_stat": kpss_stat, "kpss_p": kpss_p,
            "verdict": verdict}


def ljung_box_lags(n: int, season: int) -> int:
    """
    Lags for the Ljung-Box test, the FPP3 rule of thumb: 10 for non-seasonal
    data, 2m for seasonal data, but no more than T/5.
    (https://otexts.com/fpp3/diagnostics.html)
    """
    wanted = 2 * season if season > 1 else 10
    return int(max(1, min(wanted, n // 5)))


def ljung_box(residuals: pd.Series, season: int) -> dict:
    """Ljung-Box: null = no autocorrelation left in the residuals."""
    r = residuals.dropna().to_numpy(dtype=float)
    lags = ljung_box_lags(len(r), season)
    if len(r) < 10:
        return {"lags": lags, "stat": np.nan, "p": np.nan,
                "verdict": "Too few one-step errors for the test (need at least 10)."}
    res = acorr_ljungbox(r, lags=[lags], return_df=True)
    stat, p = float(res["lb_stat"].iloc[0]), float(res["lb_pvalue"].iloc[0])
    verdict = ("No significant autocorrelation left (p >= 0.05): the model captured the pattern."
               if p >= 0.05 else
               "Significant autocorrelation left (p < 0.05): there is still structure the model missed.")
    return {"lags": lags, "stat": stat, "p": p, "verdict": verdict}


def residual_series(cv: pd.DataFrame, model: str, mode: str, uid: str) -> pd.DataFrame:
    """Backtest errors (actual - forecast) over time for one model and strategy."""
    g = cv[(cv["model"] == model) & (cv["mode"] == mode) & (cv["unique_id"] == uid)].sort_values("ds")
    return pd.DataFrame({"ds": g["ds"], "residual": g["y"] - g["yhat"]})


def test_residuals(cv: pd.DataFrame, model: str, uid: str) -> pd.DataFrame | None:
    """
    The errors the Ljung-Box test is run on: the model's one-step-ahead backtest
    errors (one per period, consecutive), or None if one step wasn't run.

    Errors of an h-step forecast are autocorrelated by construction (one bad
    start carries through all h steps), so testing them would report
    "structure left" even for a perfect model. The textbook test is on
    one-step errors (FPP3 5.4).
    """
    one = residual_series(cv, model, "one_step", uid)
    return one if not one.empty else None
