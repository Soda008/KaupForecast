"""
Evaluation: forecast-accuracy metrics and the backtest leaderboard.

Metrics are written out with numpy so it is easy to see exactly what each
one computes.
"""

import numpy as np
import pandas as pd


def rmse(y, yhat) -> float:
    """Root mean squared error: punishes big misses."""
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mae(y, yhat) -> float:
    """Mean absolute error: average size of a miss, in the data's units."""
    return float(np.mean(np.abs(y - yhat)))


def mape(y, yhat) -> float:
    """Mean absolute percentage error (%). Periods where y == 0 are skipped."""
    mask = y != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def smape(y, yhat) -> float:
    """Symmetric MAPE (%), bounded between 0 and 200."""
    denom = np.abs(y) + np.abs(yhat)
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(2 * np.abs(y[mask] - yhat[mask]) / denom[mask]) * 100)


METRIC_FUNCS = {"RMSE": rmse, "MAE": mae, "MAPE": mape, "sMAPE": smape}


def metrics_per_window(cv: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """One row per (model, backtest window) with every metric."""
    rows = []
    for cutoff, window in cv.groupby("cutoff"):
        y = window["y"].to_numpy(dtype=float)
        for model in models:
            yhat = window[model].to_numpy(dtype=float)
            row = {"model": model, "cutoff": cutoff}
            row.update({name: func(y, yhat) for name, func in METRIC_FUNCS.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def leaderboard(per_window: pd.DataFrame, rank_metric: str) -> pd.DataFrame:
    """Average each metric across windows and rank models (1 = best) by `rank_metric`."""
    summary = per_window.groupby("model")[list(METRIC_FUNCS)].mean()
    summary = summary.sort_values(rank_metric)
    summary.insert(0, "rank", range(1, len(summary) + 1))
    return summary.reset_index()
