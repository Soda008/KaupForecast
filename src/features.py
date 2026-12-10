"""
Feature engineering for the machine-learning models (mlforecast).

Statistical and neural models work on the raw series, but regression models
need explicit features. mlforecast builds them from these settings:
  - lags:             past values of y (y[t-1], y[t-12], ...)
  - lag transforms:   rolling / expanding / exponentially weighted statistics of a lag
  - date features:    calendar info such as month or day of week
  - exogenous lags:   other columns of your file, shifted so their future values are known
  - target transform: differencing (undone automatically when predicting)

Docs: https://nixtlaverse.nixtla.io/mlforecast/lag_transforms.html
"""

import pandas as pd
from mlforecast import lag_transforms as lt
from mlforecast.target_transforms import Differences

from src.models.params import parse_int_list
from src.settings import DATE_COL, FREQUENCIES, ID_COL


def parse_lags(text: str) -> list[int]:
    """Turn '1, 12' into [1, 12]. Raises ValueError with a readable message."""
    try:
        lags = sorted(set(parse_int_list(text)))
    except ValueError:
        raise ValueError(f"Lags must be whole numbers separated by commas, got '{text}'.")
    if lags[0] < 1:
        raise ValueError("Every lag must be 1 or more.")
    return lags


def lag_transforms(config: dict) -> dict:
    """{lag: [transform objects]} built from the chosen transform names and window sizes."""
    names = config["ml_lag_transforms"]
    if not names:
        return {}
    windows = parse_int_list(config["ml_lt_windows"])
    if min(windows) < 1:
        raise ValueError("Lag-transform window sizes must be 1 or more.")
    season = max(config["season_length"], 1)
    out = []
    for name in names:
        if name == "rolling_mean":
            out += [lt.RollingMean(window_size=w) for w in windows]
        elif name == "rolling_std":
            out += [lt.RollingStd(window_size=max(w, 2)) for w in windows]
        elif name == "rolling_min":
            out += [lt.RollingMin(window_size=w) for w in windows]
        elif name == "rolling_max":
            out += [lt.RollingMax(window_size=w) for w in windows]
        elif name == "seasonal_rolling_mean" and season > 1:
            out += [lt.SeasonalRollingMean(season_length=season, window_size=w) for w in windows]
        elif name == "expanding_mean":
            out.append(lt.ExpandingMean())
        elif name == "expanding_std":
            out.append(lt.ExpandingStd())
        elif name == "ewm_mean":
            out.append(lt.ExponentiallyWeightedMean(alpha=config["ml_ewm_alpha"]))
    return {int(config["ml_lt_lag"]): out} if out else {}


def target_transforms(config: dict) -> list:
    """mlforecast's own differencing (applied to ML models instead of the global one)."""
    lags = []
    if config["diff_first"]:
        lags.append(1)
    if config["diff_seasonal"] and config["season_length"] > 1:
        lags.append(config["season_length"])
    return [Differences(lags)] if lags else []


def exog_lag(config: dict) -> int:
    """How far exogenous columns are shifted. Must be >= horizon so future values are known."""
    return config["exog_lag"] or config["horizon"]


def add_exog_lags(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[str], pd.DataFrame | None]:
    """
    Shift each chosen exogenous column by `exog_lag` periods (per series).

    Returns (df with the lagged columns, their names, future values for the next
    `exog_lag` periods). Because the shift is at least the horizon, every
    future value comes from data we already have: no peeking.
    """
    cols = [c for c in config["exog_cols"] if c in df.columns]
    if not cols:
        return df, [], None
    k = exog_lag(config)
    freq = FREQUENCIES[config["freq_label"]][0]
    if k < config["horizon"]:
        raise ValueError(f"The exogenous lag ({k}) must be at least the horizon "
                         f"({config['horizon']}), otherwise future values would be unknown.")
    lagged = {f"{c}_lag{k}": c for c in cols}
    out = df.copy()
    future_frames = []
    for uid, part in out.groupby(ID_COL, sort=False):
        tail = part.tail(k)
        future = pd.DataFrame({ID_COL: uid, DATE_COL: pd.date_range(part[DATE_COL].iloc[-1], periods=k + 1, freq=freq)[1:]})
        for new, old in lagged.items():
            future[new] = tail[old].to_numpy()
        future_frames.append(future)
    for new, old in lagged.items():
        out[new] = out.groupby(ID_COL, sort=False)[old].shift(k)
    out = out.drop(columns=cols).dropna(subset=list(lagged)).reset_index(drop=True)
    return out, list(lagged), pd.concat(future_frames, ignore_index=True)

