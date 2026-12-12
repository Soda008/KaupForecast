"""
Target transformations, applied before the data reaches the models and
undone on every forecast, so all results are back in the original units.

Two layers:
  1. A monotone transform: log, log1p or Box-Cox (per series). Because it is
     monotone, a prediction interval's bounds can be transformed back exactly.
  2. Differencing: first and/or seasonal. For statsforecast and neuralforecast
     it is applied here; mlforecast uses its own `Differences` target
     transform instead (src/features.py), which it undoes itself.

Undoing differencing needs the real values up to each forecast's cutoff:
    level[t] = diff[t] + level[t - lag]
where level[t - lag] is the real value if it is at or before the cutoff and
the model's own (undone) forecast otherwise. Interval bounds cannot be
undifferenced this way (errors add up over steps), so model-based intervals
are dropped when differencing is on; conformal intervals, which are computed
afterwards on the original scale, still work.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import inv_boxcox

from src.data_loader import DataError
from src.settings import DATE_COL, ID_COL, TARGET_COL


@dataclass
class TransformState:
    kind: str = "none"
    lambdas: dict = field(default_factory=dict)     # Box-Cox lambda per series
    diff_lags: list = field(default_factory=list)
    levels: dict = field(default_factory=dict)      # {uid: [z, z after lag1, ...]} as arrays
    positions: dict = field(default_factory=dict)   # {uid: {ds: position}}

    @property
    def differenced(self) -> bool:
        return bool(self.diff_lags)


def diff_lags(config: dict) -> list[int]:
    lags = []
    if config["diff_first"]:
        lags.append(1)
    if config["diff_seasonal"] and config["season_length"] > 1:
        lags.append(config["season_length"])
    return lags


# ---------------------------------------------------------------------------
# 1. Monotone transforms
# ---------------------------------------------------------------------------
def apply_monotone(df: pd.DataFrame, config: dict, holdout: int = 0) -> tuple[pd.DataFrame, TransformState]:
    """
    `holdout`: the last periods of each series that the backtest scores. An
    estimated Box-Cox lambda is fitted without them, so the backtest's test
    periods never influence the transform (no peeking at the answers).
    """
    kind = config["transform"]
    state = TransformState(kind=kind)
    if kind == "none":
        return df, state
    y = df[TARGET_COL]
    if kind in ("log", "boxcox") and (y <= 0).any():
        raise DataError(f"The {kind} transform needs every value to be above 0 "
                        f"(found a minimum of {y.min():g}). Try log1p or no transform.")
    if kind == "log1p" and (y <= -1).any():
        raise DataError("log1p needs every value to be above -1.")
    out = df.copy()
    if kind == "log":
        out[TARGET_COL] = np.log(y)
    elif kind == "log1p":
        out[TARGET_COL] = np.log1p(y)
    else:
        for uid, idx in out.groupby(ID_COL).groups.items():
            values = out.loc[idx, TARGET_COL].to_numpy(dtype=float)
            train = values[:-holdout] if 0 < holdout < len(values) - 2 else values
            lam = stats.boxcox(train)[1] if config["boxcox_auto"] else config["boxcox_lambda"]
            state.lambdas[str(uid)] = float(lam)
            out.loc[idx, TARGET_COL] = stats.boxcox(values, lmbda=lam)
    return out, state


def invert_monotone(values: np.ndarray, uids: np.ndarray, state: TransformState) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if state.kind == "log":
        return np.exp(values)
    if state.kind == "log1p":
        return np.expm1(values)
    if state.kind == "boxcox":
        out = np.empty_like(values)
        for uid in np.unique(uids):
            mask = uids == uid
            out[mask] = inv_boxcox(values[mask], state.lambdas[str(uid)])
        return out
    return values


# ---------------------------------------------------------------------------
# 2. Differencing
# ---------------------------------------------------------------------------
def apply_differencing(df: pd.DataFrame, lags: list[int], state: TransformState) -> pd.DataFrame:
    """Difference y per series; remember each intermediate level for undoing it."""
    state.diff_lags = list(lags)
    if not lags:
        return df
    out = df.copy()
    for uid, part in df.groupby(ID_COL, sort=False):
        series = part[TARGET_COL].to_numpy(dtype=float)
        levels = [series]
        for lag in lags:
            prev = levels[-1]
            diffed = np.full_like(prev, np.nan)
            diffed[lag:] = prev[lag:] - prev[:-lag]
            levels.append(diffed)
        state.levels[str(uid)] = levels
        state.positions[str(uid)] = {d: i for i, d in enumerate(part[DATE_COL])}
        out.loc[part.index, TARGET_COL] = levels[-1]
    return out.dropna(subset=[TARGET_COL]).reset_index(drop=True)


def invert_differencing(long: pd.DataFrame, state: TransformState, extra_steps: dict | None = None) -> pd.DataFrame:
    """
    Undo differencing on `yhat` for every forecast path (series x cutoff x model x seed).
    `long` must have a `cutoff` column. Future dates beyond the data are placed
    after the last known position.
    """
    if not state.differenced:
        return long
    out = long.copy()
    group_cols = [c for c in (ID_COL, "cutoff", "model", "seed") if c in out.columns]
    out = out.sort_values([*group_cols, DATE_COL])
    new_yhat = out["yhat"].to_numpy(dtype=float).copy()
    for _, idx in out.groupby(group_cols, sort=False).indices.items():
        rows = out.iloc[idx]
        uid = str(rows[ID_COL].iloc[0])
        levels, pos = state.levels[uid], state.positions[uid]
        last = len(levels[0]) - 1
        c = pos.get(rows["cutoff"].iloc[0], last)
        p = np.arange(c + 1, c + 1 + len(rows))
        cur = rows["yhat"].to_numpy(dtype=float)
        for j in range(len(state.diff_lags), 0, -1):      # undo the last difference first
            lag, known = state.diff_lags[j - 1], levels[j - 1]
            rebuilt = np.empty_like(cur)
            for k, pk in enumerate(p):
                src = pk - lag
                rebuilt[k] = cur[k] + (known[src] if src <= c else rebuilt[k - lag])
            cur = rebuilt
        new_yhat[idx] = cur
    out["yhat"] = new_yhat
    interval_cols = [c for c in out.columns if c.startswith(("lo_", "hi_"))]
    out[interval_cols] = np.nan
    return out.sort_index()


# ---------------------------------------------------------------------------
# Convenience for the EDA tab: the series before and after the transforms.
# ---------------------------------------------------------------------------
def preview(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    mono, state = apply_monotone(df, config)
    return apply_differencing(mono, diff_lags(config), state)
