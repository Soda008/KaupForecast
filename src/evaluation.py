"""
Evaluation: forecast-accuracy metrics and the backtest leaderboard.

Metrics are written out with numpy so it is easy to see what each computes
(they match utilsforecast.losses: https://nixtlaverse.nixtla.io/utilsforecast/losses.html).

Every model is scored per backtest *fold* (one rolling window), so the
leaderboard can show the spread of errors across folds, not one lucky number.
"""

import numpy as np
import pandas as pd

from src.settings import DATE_COL, ID_COL, METRICS, TARGET_COL

# Leaderboard order: the strategies that make a real h-period forecast first.
MODE_ORDER = ["multi_step", "multi_output", "one_step"]


def rmse(y, yhat) -> float:
    """Root mean squared error: punishes big misses."""
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mae(y, yhat) -> float:
    """Mean absolute error: average size of a miss, in the data's units."""
    return float(np.mean(np.abs(y - yhat)))


def mape(y, yhat) -> float:
    """Mean absolute percentage error (%). Periods where y == 0 are skipped (MAPE breaks there)."""
    mask = y != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def smape(y, yhat) -> float:
    """Symmetric MAPE (%), bounded between 0 and 200; copes with zeros better than MAPE."""
    denom = np.abs(y) + np.abs(yhat)
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(2 * np.abs(y[mask] - yhat[mask]) / denom[mask]) * 100)


def mase(y, yhat, scale: float) -> float:
    """
    Mean absolute scaled error: MAE divided by the in-sample MAE of a seasonal
    naive forecast. Below 1 = better than seasonal naive on the training data.
    """
    if not scale or not np.isfinite(scale):
        return float("nan")
    return mae(y, yhat) / scale


def assign_folds(cv: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Fold = one rolling window. Multi-step/-output windows are their cutoffs;
    one-step points are grouped into chunks of `horizon` consecutive periods so
    the spread is comparable across strategies.
    """
    cv = cv.copy()
    cv["fold"] = cv.groupby([ID_COL, "model", "mode"])["cutoff"].rank(method="dense").astype(int)
    one = cv["mode"] == "one_step"
    if one.any():
        part = cv[one].sort_values([ID_COL, "model", DATE_COL])
        cv.loc[part.index, "fold"] = part.groupby([ID_COL, "model"]).cumcount() // horizon + 1
    return cv


def _mase_scales(df: pd.DataFrame, season: int) -> dict:
    """{uid: (dates, cumulative seasonal |diff|, counts)} for fast 'scale up to date' lookups."""
    out = {}
    m = max(season, 1)
    for uid, part in df.groupby(ID_COL):
        y = part[TARGET_COL].to_numpy(dtype=float)
        d = np.full(len(y), np.nan)
        d[m:] = np.abs(y[m:] - y[:-m])
        valid = ~np.isnan(d)
        out[str(uid)] = (part[DATE_COL].to_numpy(), np.cumsum(np.where(valid, d, 0)), np.cumsum(valid))
    return out


def metrics_per_fold(cv: pd.DataFrame, df: pd.DataFrame, season: int, horizon: int) -> pd.DataFrame:
    """One row per (model, mode, series, fold) with every metric."""
    cv = assign_folds(cv, horizon)
    scales = _mase_scales(df, season)
    rows = []
    for (uid, model, mode, fold), g in cv.groupby([ID_COL, "model", "mode", "fold"]):
        y, yhat = g["y"].to_numpy(dtype=float), g["yhat"].to_numpy(dtype=float)
        dates, csum, cnt = scales[str(uid)]
        end = np.searchsorted(dates, g[DATE_COL].min().to_datetime64()) - 1  # last training row
        scale = csum[end] / cnt[end] if end >= 0 and cnt[end] > 0 else np.nan
        rows.append({"model": model, "mode": mode, ID_COL: uid, "fold": fold,
                     "start": g[DATE_COL].min(), "RMSE": rmse(y, yhat), "MAE": mae(y, yhat),
                     "MAPE": mape(y, yhat), "sMAPE": smape(y, yhat), "MASE": mase(y, yhat, scale)})
    return pd.DataFrame(rows)


def leaderboard(per_fold: pd.DataFrame, rank_metric: str, benchmark: str | None = None) -> pd.DataFrame:
    """
    Average each metric across folds (and series), rank models (1 = best) by
    `rank_metric` *within each horizon strategy*, and show whether each beats
    the seasonal naive benchmark.

    Strategies are not ranked against each other: one-step forecasts use the
    real value of every previous period, so they would always "win" while
    being impossible to use for a real h-period forecast. Multi-period
    strategies are listed first.
    """
    grouped = per_fold.groupby(["model", "mode"])
    summary = grouped[METRICS].mean()
    summary[f"{rank_metric} std"] = grouped[rank_metric].std()
    summary["folds"] = grouped["fold"].nunique()
    summary = summary.reset_index()
    summary["_order"] = summary["mode"].map({m: i for i, m in enumerate(MODE_ORDER)})
    summary = summary.sort_values(["_order", rank_metric], na_position="last").drop(columns="_order")
    summary.insert(0, "rank", summary.groupby("mode").cumcount() + 1)
    if benchmark is not None:
        bench = summary[summary["model"] == benchmark].set_index("mode")[rank_metric]
        # Seasonal naive has no multi-output version (statsforecast), but its forecasts are
        # identical under every strategy, so multi-output models face its multi-step score.
        if "multi_step" in bench.index and "multi_output" not in bench.index:
            bench["multi_output"] = bench["multi_step"]
        summary["beats benchmark"] = [
            None if model == benchmark or mode not in bench.index else bool(score < bench[mode])
            for model, mode, score in zip(summary["model"], summary["mode"], summary[rank_metric])]
    return summary.reset_index(drop=True)
