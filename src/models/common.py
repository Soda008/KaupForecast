"""
Helpers shared by the three library modules.

Every library returns "wide" tables (one column per model, plus columns such
as `Model-lo-80`). The rest of the app works with one "long" table instead:

    unique_id | ds | cutoff | y | model | yhat | lo_80 | hi_80 | lo_95 | hi_95 | ...

so results from different libraries and horizon strategies can simply be
stacked.
"""

import numpy as np
import pandas as pd

from src.settings import DATE_COL, ID_COL


def backtest_plan(mode: str, config: dict) -> dict:
    """
    Window settings for each horizon strategy. All strategies score the same
    test stretch: the last (n_windows - 1) * step + horizon periods.
    """
    h, w = config["horizon"], config["n_windows"]
    step = config["step_size"] or h
    if mode == "one_step":
        return {"h": 1, "n_windows": (w - 1) * step + h, "step_size": 1, "refit": False}
    return {"h": h, "n_windows": w, "step_size": step, "refit": config["refit"]}


def future_h(mode: str, config: dict) -> int:
    """One-step mode can only forecast the next period."""
    return 1 if mode == "one_step" else config["horizon"]


def wide_to_long(wide: pd.DataFrame, aliases: list[str], levels: list[int]) -> pd.DataFrame:
    """Turn library output (one column per model) into the app's long format."""
    keys = [c for c in (ID_COL, DATE_COL, "cutoff", "y") if c in wide.columns]
    frames = []
    for alias in aliases:
        point = alias if alias in wide.columns else f"{alias}-median"
        if point not in wide.columns:
            continue
        part = wide[keys].copy()
        part["model"] = alias
        part["yhat"] = wide[point].to_numpy(dtype=float)
        for lv in levels:
            for side in ("lo", "hi"):
                col = f"{alias}-{side}-{lv}"
                part[f"{side}_{lv}"] = wide[col].to_numpy(dtype=float) if col in wide.columns else np.nan
        frames.append(part)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out[ID_COL] = out[ID_COL].astype(str)
    return out


def exog_frame(df: pd.DataFrame, exog_cols: list[str]) -> pd.DataFrame:
    """The id/date/target columns plus the chosen exogenous columns."""
    return df[[ID_COL, DATE_COL, "y", *exog_cols]]
