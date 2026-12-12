"""
Conformal prediction intervals, computed the same way for every model.

How mlforecast does it (PredictionIntervals, see
https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/prediction_intervals.html):
  1. Run a rolling backtest with n_windows windows of h steps.
  2. Conformity score = absolute error |y - yhat| for every window and step.
  3. For a new forecast at step k, use the n scores for step k:
       "distribution" (default): build 2n candidate values yhat - s_i and yhat + s_i
                                 and take their alpha/2 and 1 - alpha/2 quantiles.
       "error":                  yhat +/- the level-quantile of the scores.
This module applies exactly that recipe to the backtest the app already ran
(any library, any horizon strategy, original units), so mlforecast,
statsforecast and neuralforecast models all get comparable intervals.
statsforecast (ConformalIntervals) and neuralforecast (PredictionIntervals)
implement the same idea.

Honest coverage: when scoring the backtest itself, the intervals for one
window are built only from the *other* windows' scores (leave-one-window-out),
so a window never sees its own errors.
"""

import numpy as np
import pandas as pd

from src.settings import DATE_COL, ID_COL

GROUP = [ID_COL, "model", "mode"]
N_COL = "conf_errors"  # how many past errors each conformal interval was built from


def errors_needed(level: float) -> int:
    """
    Fewest past errors for a conformal interval to be able to reach `level`%:
    with n errors the widest band that can be built covers about n / (n + 1)
    of new values, so n >= level / (100 - level). 80% -> 4, 90% -> 9, 95% -> 19.
    """
    return int(np.ceil(level / (100 - level) - 1e-9))


def add_steps(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Number the forecast steps 1..h inside each forecast path."""
    df = df.sort_values([*by, DATE_COL]).copy()
    df["step"] = df.groupby(by, sort=False).cumcount() + 1
    return df


def _bounds(yhat: np.ndarray, scores: np.ndarray, level: float, method: str):
    """yhat: (m,), scores: (m, n) -> lo, hi arrays of shape (m,)."""
    if scores.shape[1] == 0:
        nan = np.full(len(yhat), np.nan)
        return nan, nan
    alpha = 1 - level / 100
    if method == "error":
        q = np.quantile(scores, level / 100, axis=1)
        return yhat - q, yhat + q
    samples = np.concatenate([yhat[:, None] - scores, yhat[:, None] + scores], axis=1)
    return (np.quantile(samples, alpha / 2, axis=1),
            np.quantile(samples, 1 - alpha / 2, axis=1))


def add_conformal(cv: pd.DataFrame, fc: pd.DataFrame | None, levels: list[int],
                  method: str = "distribution") -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Add conf_lo_<level> / conf_hi_<level> columns to the backtest and the future forecast."""
    cv = add_steps(cv, [*GROUP, "cutoff"])
    cv["_score"] = (cv["y"] - cv["yhat"]).abs()
    cv[N_COL] = 0
    for lv in levels:
        cv[f"conf_lo_{lv}"] = np.nan
        cv[f"conf_hi_{lv}"] = np.nan

    # Backtest: leave-one-window-out.
    for _, idx in cv.groupby([*GROUP, "step"], sort=False).indices.items():
        part = cv.iloc[idx]
        scores = part["_score"].to_numpy()
        n = len(scores)
        cv.iloc[idx, cv.columns.get_loc(N_COL)] = n - 1
        if n < 2:
            continue
        others = np.array([np.delete(scores, i) for i in range(n)])  # (n, n-1)
        for lv in levels:
            lo, hi = _bounds(part["yhat"].to_numpy(), others, lv, method)
            cv.iloc[idx, cv.columns.get_loc(f"conf_lo_{lv}")] = lo
            cv.iloc[idx, cv.columns.get_loc(f"conf_hi_{lv}")] = hi

    if fc is not None and not fc.empty:
        fc = add_steps(fc, GROUP)
        fc[N_COL] = 0
        for lv in levels:
            fc[f"conf_lo_{lv}"] = np.nan
            fc[f"conf_hi_{lv}"] = np.nan
        score_table = {key: g["_score"].to_numpy() for key, g in cv.groupby([*GROUP, "step"])}
        for key, idx in fc.groupby([*GROUP, "step"], sort=False).indices.items():
            scores = score_table.get(key)
            if scores is None or len(scores) < 1:
                continue
            fc.iloc[idx, fc.columns.get_loc(N_COL)] = len(scores)
            part = fc.iloc[idx]
            matrix = np.tile(scores, (len(part), 1))
            for lv in levels:
                lo, hi = _bounds(part["yhat"].to_numpy(), matrix, lv, method)
                fc.iloc[idx, fc.columns.get_loc(f"conf_lo_{lv}")] = lo
                fc.iloc[idx, fc.columns.get_loc(f"conf_hi_{lv}")] = hi
    return cv.drop(columns="_score"), fc


def coverage_table(cv: pd.DataFrame, levels: list[int]) -> pd.DataFrame:
    """How often the actual value fell inside each interval, and the average width."""
    rows = []
    for (model, mode), g in cv.groupby(["model", "mode"]):
        row = {"model": model, "mode": mode}
        for kind, prefix in (("model", ""), ("conformal", "conf_")):
            for lv in levels:
                lo, hi = g[f"{prefix}lo_{lv}"], g[f"{prefix}hi_{lv}"]
                ok = lo.notna() & hi.notna()
                if ok.sum() == 0:
                    continue
                inside = ((g["y"] >= lo) & (g["y"] <= hi))[ok]
                row[f"{kind} {lv}% coverage"] = inside.mean() * 100
                row[f"{kind} {lv}% width"] = (hi - lo)[ok].mean()
        if N_COL in g.columns:
            row["conformal errors per step"] = int(g[N_COL].min())
        rows.append(row)
    return pd.DataFrame(rows)
