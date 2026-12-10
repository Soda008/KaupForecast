"""
Text summaries of the data, settings and results, shared by the AI
assistant (as context for the AI model) and the printable report.
"""

import pandas as pd

from src.models import CATALOG
from src.settings import DATE_COL, ID_COL, MODES
from ui import diagnostics_tab, results_tab


def data_text(df: pd.DataFrame, dataset: dict, config: dict) -> str:
    sizes = df.groupby(ID_COL).size()
    series = (f"{df[ID_COL].nunique()} series ({', '.join(map(str, sorted(df[ID_COL].unique())[:10]))})"
              if df[ID_COL].nunique() > 1 else "1 series")
    exog = f" Exogenous features: {', '.join(config['exog_cols'])}." if config["exog_cols"] else ""
    return (f"Dataset '{dataset['name']}', target column '{dataset['value_col']}', {series}, "
            f"{sizes.min()}{'-' + str(sizes.max()) if sizes.max() != sizes.min() else ''} {config['freq_label'].lower()} "
            f"periods from {df[DATE_COL].min():%Y-%m-%d} to {df[DATE_COL].max():%Y-%m-%d}. "
            f"Season length {config['season_length']}.{exog}")


def settings_text(config: dict, models: list[dict]) -> str:
    step = config["step_size"] or config["horizon"]
    transform = config["transform"]
    if transform == "boxcox":
        transform += " (lambda estimated)" if config["boxcox_auto"] else f" (lambda {config['boxcox_lambda']})"
    diffs = [d for d, on in (("first", config["diff_first"]), ("seasonal", config["diff_seasonal"])) if on]
    lines = [
        f"- Horizon {config['horizon']}, {config['n_windows']} rolling backtest windows, step {step}, "
        f"refit every window: {config['refit']}, preset {config['preset']}.",
        f"- Strategies: {', '.join(MODES[m] for m in config['modes'])}.",
        f"- Transform: {transform}; differencing: {', '.join(diffs) or 'none'}.",
        f"- ML features: lags [{config['ml_lags']}], date features {config['ml_date_features'] or 'none'}, "
        f"lag transforms {config['ml_lag_transforms'] or 'none'}.",
        f"- Intervals: levels {sorted(config['levels'])}, model-based {config['model_intervals']}, "
        f"conformal {config['conformal_intervals']} ({config['conformal_method']}).",
        f"- Network seeds: {config['n_seeds']}. Models ranked by {config['rank_metric']}.",
        f"- Models: {', '.join(f'{m['alias']} ({m['model']})' for m in models)}.",
    ]
    return "\n".join(lines)


def models_table(models: list[dict]) -> pd.DataFrame:
    rows = []
    for m in models:
        info = CATALOG[m["model"]]
        changed = {k: v for k, v in m["params"].items() if v != info.defaults().get(k)}
        rows.append({"alias": m["alias"], "model": m["model"], "library": info.library,
                     "non-default hyperparameters": ", ".join(f"{k}={v}" for k, v in changed.items()) or "defaults"})
    return pd.DataFrame(rows)


def eda_text(eda: dict) -> str:
    parts = []
    if eda.get("strength"):
        s = eda["strength"]
        parts.append(f"- Strength of trend {s['trend']:.2f}, seasonality {s['seasonal']:.2f} (0-1 scale).")
    if eda.get("tests"):
        t = eda["tests"]
        parts.append(f"- ADF p = {t['adf_p']:.4f}, KPSS p = {t['kpss_p']:.4f}. {t['verdict']}")
    return "\n".join(parts)


def residual_text(results: dict) -> str:
    model, mode = results_tab.best(results)
    uid = sorted(results["df"][ID_COL].unique())[0]
    check = diagnostics_tab.residual_check(results, model, mode, uid)
    if check is None:
        return ""
    lb = check["ljung_box"]
    p = "n/a" if lb["p"] != lb["p"] else f"{lb['p']:.4f}"
    return (f"{model} ({MODES[mode]}), series {uid}: mean residual {check['mean']:,.3f}, std {check['std']:,.3f}, "
            f"Ljung-Box p = {p} at {lb['lags']} lags. {lb['verdict']}")


def forecast_choice(results: dict) -> tuple[str, str]:
    """Best model to show as 'the forecast'. One-step can only forecast one period,
    so the best multi-period strategy is preferred when there is one."""
    model, mode = results_tab.best(results)
    if mode == "one_step":
        others = results["leaderboard"][results["leaderboard"]["mode"] != "one_step"]
        if not others.empty:
            model, mode = others.iloc[0]["model"], others.iloc[0]["mode"]
    return model, mode


def best_forecast_table(results: dict, max_rows: int = 24) -> pd.DataFrame | None:
    fc = results["forecast"]
    if fc is None or fc.empty:
        return None
    model, mode = forecast_choice(results)
    part = fc[(fc["model"] == model) & (fc["mode"] == mode)].sort_values([ID_COL, DATE_COL])
    cols = [ID_COL, DATE_COL, "yhat"] + [c for c in part.columns if c.startswith(("lo_", "hi_", "conf_lo", "conf_hi"))]
    out = part[cols].dropna(axis=1, how="all").head(max_rows).copy()
    if results["df"][ID_COL].nunique() == 1:
        out = out.drop(columns=ID_COL)
    out.insert(0, "model", f"{model} ({MODES[mode]})")
    return out


def ai_summary(results: dict | None, df, dataset, config, models, eda) -> dict:
    out = {"data": data_text(df, dataset, config), "settings": settings_text(config, models),
           "eda": eda_text(eda or {})}
    if results:
        out["leaderboard"] = results["leaderboard"].drop(columns=["folds"], errors="ignore")
        cov = results["coverage"]
        out["coverage"] = cov if not cov.drop(columns=["model", "mode"]).dropna(how="all").empty else None
        out["forecast"] = best_forecast_table(results)
        out["residuals"] = residual_text(results)
        out["errors"] = results["errors"]
    return out
