"""
Pipeline orchestration: run every selected library and combine the results
into one wide dataframe (one column per model).

If one library fails, its error is recorded and the others still run, so a
single broken model never takes down the whole app.
"""

import pandas as pd

from src.models import LIBRARIES
from src.settings import DATE_COL, ID_COL

KEY_COLS = [ID_COL, DATE_COL, "cutoff"]


def _run_each_library(step: str, df: pd.DataFrame, config: dict) -> tuple[list[pd.DataFrame], dict]:
    """Call `module.<step>(df, config)` for every library with models selected."""
    frames, errors = [], {}
    for lib_name, (module, config_key) in LIBRARIES.items():
        if not config[config_key]:
            continue
        try:
            out = getattr(module, step)(df, config)
            out[ID_COL] = out[ID_COL].astype(str)
            frames.append(out.reset_index(drop=True))
        except Exception as e:
            errors[lib_name] = f"{type(e).__name__}: {e}"
    return frames, errors


def _merge(frames: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """Join library outputs side by side on the key columns (keep `y` only once)."""
    merged = frames[0]
    for frame in frames[1:]:
        frame = frame.drop(columns=[c for c in ("y",) if c in frame.columns and c in merged.columns])
        merged = merged.merge(frame, on=keys, how="inner")
    return merged


def run_backtest(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame | None, dict]:
    """
    Cross-validate all selected models over `n_windows` windows of `horizon` steps.
    Returns (cv dataframe with unique_id, ds, cutoff, y, <models...>, errors).
    """
    frames, errors = _run_each_library("backtest", df, config)
    if not frames:
        return None, errors
    cv = _merge(frames, KEY_COLS)
    if cv.empty:
        errors["merge"] = "The libraries returned non-matching backtest windows."
        return None, errors
    return cv, errors


def run_forecast(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame | None, dict]:
    """
    Refit all selected models on the full history and forecast `horizon` periods.
    Returns (forecast dataframe with unique_id, ds, <models...>, errors).
    """
    frames, errors = _run_each_library("forecast", df, config)
    if not frames:
        return None, errors
    return _merge(frames, [ID_COL, DATE_COL]), errors


def model_columns(df: pd.DataFrame) -> list[str]:
    """Names of the model prediction columns in a backtest/forecast dataframe."""
    return [c for c in df.columns if c not in (*KEY_COLS, "y")]
