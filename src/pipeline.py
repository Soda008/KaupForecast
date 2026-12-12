"""
Pipeline orchestration:

    data -> exogenous lags -> transforms -> every library x every horizon strategy
         -> undo transforms -> combine seeds -> conformal intervals -> results

Results are kept in the long format described in src/models/common.py.
If one library fails for one strategy, its error is recorded and everything
else still runs, so one broken model never takes down the whole app.
"""

import time

import numpy as np
import pandas as pd

from src import features, intervals, transforms
from src.models import CATALOG, LIBRARIES
from src.settings import BENCHMARK_ALIAS, DATE_COL, FREQUENCIES, ID_COL, MODES, TARGET_COL

POINT_COLS = ["yhat"]


def with_benchmark(specs: list[dict], config: dict) -> list[dict]:
    """Seasonal naive is always on the board as the benchmark to beat (if enabled)."""
    has_it = any(s["model"] == "SeasonalNaive" and not s["params"].get("season_length") for s in specs)
    if config["include_benchmark"] and not has_it:
        return [*specs, {"model": "SeasonalNaive", "alias": BENCHMARK_ALIAS, "params": {}}]
    return specs


def benchmark_alias(specs: list[dict]) -> str | None:
    for s in specs:
        if s["alias"] == BENCHMARK_ALIAS:
            return s["alias"]
    for s in specs:
        if s["model"] == "SeasonalNaive":
            return s["alias"]
    return None


def _context(config: dict, exog_cols: list[str], x_future) -> dict:
    return {
        "freq": FREQUENCIES[config["freq_label"]][0],
        "season_length": config["season_length"],
        "levels": sorted(config["levels"]),
        "model_intervals": config["model_intervals"],
        "exog_cols": exog_cols,
        "x_future": x_future,
        "local_scaler": None if config["nn_local_scaler"] == "none" else config["nn_local_scaler"],
    }


def _restore(long: pd.DataFrame, original: pd.DataFrame, state, differenced: bool) -> pd.DataFrame:
    """Undo differencing and the monotone transform; put the real y back."""
    if long is None or long.empty:
        return long
    if "cutoff" not in long.columns:  # future forecast: the cutoff is the last real date
        last = original.groupby(ID_COL)[DATE_COL].max().rename("cutoff")
        long = long.merge(last, left_on=ID_COL, right_index=True)
        long["_future"] = True
    if differenced:
        long = transforms.invert_differencing(long, state)
    value_cols = [c for c in long.columns if c == "yhat" or c.startswith(("lo_", "hi_"))]
    uids = long[ID_COL].astype(str).to_numpy()
    for col in value_cols:
        long[col] = transforms.invert_monotone(long[col].to_numpy(), uids, state)
    if "y" in long.columns:
        real = original[[ID_COL, DATE_COL, TARGET_COL]].copy()
        real[ID_COL] = real[ID_COL].astype(str)
        long = long.drop(columns="y").merge(real, on=[ID_COL, DATE_COL], how="left")
    if "_future" in long.columns:
        long = long.drop(columns=["cutoff", "_future"])
    return long


def _combine_seeds(long: pd.DataFrame) -> pd.DataFrame:
    """Several seeds -> median forecast plus the min/max range across seeds."""
    if long is None or long.empty or "seed" not in long.columns or long["seed"].isna().all():
        return long.drop(columns="seed", errors="ignore") if long is not None else long
    keys = [c for c in (ID_COL, DATE_COL, "cutoff", "y", "model", "mode", "library") if c in long.columns]
    value_cols = [c for c in long.columns if c == "yhat" or c.startswith(("lo_", "hi_"))]
    seeded = long[long["seed"].notna()]
    plain = long[long["seed"].isna()].drop(columns="seed")
    agg = seeded.groupby(keys, dropna=False)[value_cols].median().reset_index()
    rng = seeded.groupby(keys, dropna=False)["yhat"].agg(seed_lo="min", seed_hi="max", n_seeds="count").reset_index()
    agg = agg.merge(rng, on=keys)
    return pd.concat([plain, agg], ignore_index=True)


def run(df: pd.DataFrame, specs: list[dict], config: dict, progress=None) -> dict:
    """
    Backtest and forecast every model under every selected horizon strategy.
    `progress(fraction, message)` is called as work completes (optional).
    """
    specs = with_benchmark(specs, config)
    df_x, exog_cols, x_future = features.add_exog_lags(df, config)
    step = config["step_size"] or config["horizon"]
    test_len = (config["n_windows"] - 1) * step + config["horizon"]  # periods the backtest scores
    df_mono, state = transforms.apply_monotone(df_x, config, holdout=test_len)
    df_diff = transforms.apply_differencing(df_mono, transforms.diff_lags(config), state)
    ctx = _context(config, exog_cols, x_future)

    # The auto-added benchmark always sees the raw data, so it stays a plain
    # seasonal naive whatever transforms the other models use.
    bench = [s for s in specs if s["alias"] == BENCHMARK_ALIAS]
    by_lib = {lib: [s for s in specs if CATALOG[s["model"]].library == lib and s not in bench]
              for lib in LIBRARIES}
    if bench:
        by_lib["benchmark"] = bench
    jobs = [(mode, lib) for mode in config["modes"] for lib, group in by_lib.items() if group]
    cv_frames, fc_frames, errors, timings = [], [], {}, []
    for i, (mode, lib) in enumerate(jobs):
        if progress:
            progress(i / max(len(jobs), 1), f"{MODES[mode]}: {lib}")
        module = LIBRARIES.get(lib, LIBRARIES["statsforecast"])
        # mlforecast differences internally; the other two get pre-differenced data.
        data = {"mlforecast": df_mono, "benchmark": df_x}.get(lib, df_diff)
        lib_state = transforms.TransformState() if lib == "benchmark" else state
        differenced = lib_state.differenced and lib != "mlforecast"
        start = time.perf_counter()
        try:
            cv = module.backtest(data, by_lib[lib], config, mode, ctx)
            fc = module.forecast(data, by_lib[lib], config, mode, ctx)
        except Exception as e:  # keep going with the other libraries
            errors[f"{lib} / {MODES[mode]}"] = f"{type(e).__name__}: {e}"
            continue
        timings.append({"library": lib, "mode": MODES[mode], "seconds": time.perf_counter() - start})
        if cv is None:
            continue  # strategy not available for this library
        for frame, target in ((cv, cv_frames), (fc, fc_frames)):
            frame = _restore(frame, df_x, lib_state, differenced)
            frame = frame.assign(mode=mode, library="statsforecast" if lib == "benchmark" else lib)
            target.append(_combine_seeds(frame))
    if progress:
        progress(1.0, "Scoring")

    if not cv_frames:
        return {"cv": None, "forecast": None, "errors": errors, "specs": specs}
    cv = pd.concat(cv_frames, ignore_index=True).dropna(subset=["y", "yhat"])
    fc = pd.concat(fc_frames, ignore_index=True) if fc_frames else None
    levels = sorted(config["levels"])
    if config["conformal_intervals"]:
        cv, fc = intervals.add_conformal(cv, fc, levels, config["conformal_method"])
    else:
        cv = intervals.add_steps(cv, [ID_COL, "model", "mode", "cutoff"])
        fc = intervals.add_steps(fc, [ID_COL, "model", "mode"]) if fc is not None else None
    return {"cv": cv, "forecast": fc, "errors": errors, "specs": specs, "timings": pd.DataFrame(timings),
            "transform_state": state, "exog_used": exog_cols, "benchmark": benchmark_alias(specs)}


def interval_columns(levels: list[int], kind: str) -> list[tuple[str, str, int]]:
    """[(lo_col, hi_col, level), ...] for kind 'model' or 'conformal'."""
    prefix = "conf_" if kind == "conformal" else ""
    return [(f"{prefix}lo_{lv}", f"{prefix}hi_{lv}", lv) for lv in sorted(levels)]


def has_values(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and bool(np.isfinite(df[col].to_numpy(dtype=float)).any())
