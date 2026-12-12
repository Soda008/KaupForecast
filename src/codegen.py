"""
"Show me the code": turn the current settings into a standalone Python
script that reproduces the backtests with the three Nixtla libraries, ready
to paste into a notebook.

The generated code is intentionally plain (no app helpers), so it doubles as
a reference for how each library is called.
"""

from src.models import CATALOG
from src.models.neural_models import _needs_val
from src.models.params import resolve
from src.settings import FREQUENCIES, RANDOM_SEED

INDENT = "    "


def _kw(d: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in d.items())


def _stats_expr(spec: dict, season: int) -> str:
    name, p = spec["model"], resolve(CATALOG[spec["model"]], spec["params"])
    m = p.pop("season_length", 0) or season
    alias = spec["alias"]
    if name == "ARIMA":
        return (f"ARIMA(order=({p['p']}, {p['d']}, {p['q']}), seasonal_order=({p['P']}, {p['D']}, {p['Q']}), "
                f"season_length={m}, include_mean={p['include_mean']}, include_drift={p['include_drift']}, alias={alias!r})")
    if name == "AutoETS":
        return f"AutoETS(season_length={m}, model={p['model']!r}, damped={True if p['damped'] else None}, alias={alias!r})"
    if name == "MSTL":
        seasons = [m] + ([p["second_season"]] if p["second_season"] else [])
        return f"MSTL(season_length={seasons}, trend_forecaster=AutoETS(model='ZZN'), alias={alias!r})"
    uses_season = "season_length" in {x.name for x in CATALOG[name].params}
    args = ({"season_length": m} if uses_season else {}) | p
    return f"{name}({_kw(args)}, alias={alias!r})" if args else f"{name}(alias={alias!r})"


def _ml_expr(spec: dict) -> tuple[str, str]:
    name, p = spec["model"], resolve(CATALOG[spec["model"]], spec["params"])
    imports = {
        "LinearRegression": "from sklearn.linear_model import LinearRegression",
        "Ridge": "from sklearn.linear_model import Ridge",
        "Lasso": "from sklearn.linear_model import Lasso",
        "ElasticNet": "from sklearn.linear_model import ElasticNet",
        "KNeighbors": "from sklearn.neighbors import KNeighborsRegressor",
        "SVR": "from sklearn.svm import SVR",
        "DecisionTree": "from sklearn.tree import DecisionTreeRegressor",
        "RandomForest": "from sklearn.ensemble import RandomForestRegressor",
        "ExtraTrees": "from sklearn.ensemble import ExtraTreesRegressor",
        "HistGradientBoosting": "from sklearn.ensemble import HistGradientBoostingRegressor",
        "LightGBM": "from lightgbm import LGBMRegressor",
        "XGBoost": "from xgboost import XGBRegressor",
    }
    cls = {"KNeighbors": "KNeighborsRegressor", "DecisionTree": "DecisionTreeRegressor",
           "RandomForest": "RandomForestRegressor", "ExtraTrees": "ExtraTreesRegressor",
           "HistGradientBoosting": "HistGradientBoostingRegressor", "LightGBM": "LGBMRegressor",
           "XGBoost": "XGBRegressor"}.get(name, name)
    if "max_depth" in p and name != "XGBoost":
        p["max_depth"] = (-1 if name == "LightGBM" else None) if p["max_depth"] == 0 else p["max_depth"]
    if p.get("max_features") == "1.0":
        p["max_features"] = 1.0
    if name in ("Lasso", "ElasticNet"):
        p["max_iter"] = 10000
    if name in ("RandomForest", "ExtraTrees", "DecisionTree", "HistGradientBoosting", "LightGBM", "XGBoost"):
        p["random_state"] = RANDOM_SEED
    if name == "LightGBM":
        p["verbosity"] = -1
    if name == "XGBoost":
        p["verbosity"] = 0
    return imports[name], f"{cls}({_kw(p)})"


def _nn_expr(spec: dict, h: str, config: dict, levels: list[int], recurrent: bool | None = None) -> str:
    info = CATALOG[spec["model"]]
    p = resolve(info, spec["params"])
    loss_name = p.pop("loss")
    if "intervals" in loss_name and config["model_intervals"]:
        loss = (f"MQLoss(level={levels})" if loss_name.startswith("MQ")
                else f"DistributionLoss(distribution={loss_name.split()[0]!r}, level={levels})")
    else:
        loss = "MSE()" if loss_name == "MSE" else "MAE()"
    if info.is_auto:
        n = p["num_samples"] or 3
        return f"{info.name}(h={h}, loss={loss}, num_samples={n}, backend='optuna', alias={spec['alias']!r})"
    input_size = p.pop("input_size") or f"2 * {h}"
    extra = {k: v for k, v in p.items() if not (k == "early_stop_patience_steps" and v < 0)}
    rec = f", recurrent={recurrent}" if recurrent is not None and info.name in ("LSTM", "GRU", "RNN") else ""
    return (f"{info.name}(h={h}, input_size={input_size}, loss={loss}, {_kw(extra)}{rec}, "
            f"random_seed={RANDOM_SEED}, alias={spec['alias']!r}, accelerator='cpu')")


def _boxcox_code(config: dict, test_len: int, many_series: bool) -> str:
    """
    Box-Cox as the app does it: one lambda per series, estimated without the
    backtest's test periods. For many series, a shared-lambda alternative is
    included as comments (also valid: one transform for every series).
    """
    if not config["boxcox_auto"]:
        return ("from scipy.stats import boxcox\n"
                f"lam = {config['boxcox_lambda']}  # chosen by hand, same for every series\n"
                'df["y"] = boxcox(df["y"], lmbda=lam)')
    code = ["from scipy.stats import boxcox",
            f"TEST = {test_len}  # periods the backtest scores: lambda is estimated without them (no peeking)",
            "# One lambda per series (what the app does): each series gets its own variance fix",
            'lams = {uid: boxcox(g["y"].iloc[:-TEST])[1] for uid, g in df.groupby("unique_id")}']
    if many_series:
        code += ["# Alternative: one lambda shared by every series (uncomment to use instead)",
                 '# shared = boxcox(np.concatenate([g["y"].iloc[:-TEST] for _, g in df.groupby("unique_id")]))[1]',
                 "# lams = {uid: shared for uid in lams}"]
    code.append('df["y"] = df.groupby("unique_id")["y"].transform(lambda s: boxcox(s, lmbda=lams[s.name]))')
    return "\n".join(code)


def generate(config: dict, specs: list[dict], dataset: dict) -> str:
    """Return the Python source for the current settings."""
    freq = FREQUENCIES[config["freq_label"]][0]
    h, w = config["horizon"], config["n_windows"]
    step = config["step_size"] or h
    season = config["season_length"]
    levels = sorted(config["levels"])
    libs = {CATALOG[s["model"]].library for s in specs}
    stats = [s for s in specs if CATALOG[s["model"]].library == "statsforecast"]
    ml = [s for s in specs if CATALOG[s["model"]].library == "mlforecast"]
    nn = [s for s in specs if CATALOG[s["model"]].library == "neuralforecast"]
    lines = [
        '"""',
        "Reproduces the app's settings with the Nixtla libraries.",
        "Generated by the Nixtla Forecasting App ('Show me the code').",
        '"""',
        "import pandas as pd",
    ]
    if stats:
        names = sorted({s["model"] for s in stats} | ({"AutoETS"} if any(s["model"] == "MSTL" for s in stats) else set()))
        lines += ["from statsforecast import StatsForecast", f"from statsforecast.models import {', '.join(names)}"]
    if ml:
        lines.append("from mlforecast import MLForecast")
        if config["ml_lag_transforms"]:
            lines.append("from mlforecast import lag_transforms as lt")
        if config["diff_first"] or config["diff_seasonal"]:
            lines.append("from mlforecast.target_transforms import Differences")
        lines.append("from mlforecast.utils import PredictionIntervals")
        lines += sorted({_ml_expr(s)[0] for s in ml})
    if nn:
        names = sorted({s["model"] for s in nn if not CATALOG[s["model"]].is_auto})
        autos = sorted({s["model"] for s in nn if CATALOG[s["model"]].is_auto})
        lines.append("from neuralforecast import NeuralForecast")
        if names:
            lines.append(f"from neuralforecast.models import {', '.join(names)}")
        if autos:
            lines.append(f"from neuralforecast.auto import {', '.join(autos)}")
        lines.append("from neuralforecast.losses.pytorch import MAE, MSE, MQLoss, DistributionLoss")

    id_line = (f'df["unique_id"] = df[{dataset["id_col"]!r}].astype(str)' if dataset.get("id_col")
               else 'df["unique_id"] = "series_1"')
    lines += [
        "",
        "# 1. Data: every Nixtla library reads one long table: unique_id, ds, y",
        f"df = pd.read_csv({dataset.get('file', 'your_data.csv')!r})",
        f'df["ds"] = pd.to_datetime(df[{dataset["date_col"]!r}])',
        f'df["y"] = df[{dataset["value_col"]!r}].astype(float)',
        id_line,
        'df = df[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"])',
        f"# Resample to a regular {config['freq_label'].lower()} grid (mean), fill gaps",
        f'df = (df.set_index("ds").groupby("unique_id")["y"].resample({freq!r}).mean()'
        '.interpolate().reset_index())',
    ]
    if config["transform"] != "none":
        lines += ["", f"# Transform: {config['transform']} (undo with the inverse on the forecasts)"]
        lines.append({"log": 'df["y"] = np.log(df["y"])', "log1p": 'df["y"] = np.log1p(df["y"])',
                      "boxcox": _boxcox_code(config, (w - 1) * step + h, bool(dataset.get("id_col")))}
                     [config["transform"]])
        lines.insert(5, "import numpy as np")

    if config["diff_first"] or config["diff_seasonal"]:
        lines += ["", "# Differencing: mlforecast applies it itself (Differences below). The app also",
                  "# differences the series for statsforecast/neuralforecast and undoes it on the forecasts;",
                  "# that step is left out here to keep the script short."]
    if config["transform"] != "none":
        lines += ["# Errors below are on the transformed scale; invert the forecasts before comparing with the raw data."]
    lines += ["", f"H, N_WINDOWS, STEP = {h}, {w}, {step}   # horizon, backtest windows, step between windows",
              f"LEVELS = {levels}"]

    if stats:
        lines += ["", "# 2. statsforecast: one model per series",
                  "sf = StatsForecast(models=["]
        lines += [f"{INDENT}{_stats_expr(s, season)}," for s in stats]
        lines += [f"], freq={freq!r}, n_jobs=1)"]
        if "multi_step" in config["modes"]:
            lines.append(f"cv_stats = sf.cross_validation(df=df, h=H, n_windows=N_WINDOWS, step_size=STEP, refit={config['refit']})")
        if "one_step" in config["modes"]:
            lines.append("cv_stats_1 = sf.cross_validation(df=df, h=1, n_windows=(N_WINDOWS - 1) * STEP + H, step_size=1, refit=False)")
        lines.append("fc_stats = sf.forecast(df=df, h=H)  # = sf.fit(df) + sf.predict(h=H)")

    if ml:
        lt_items = []
        if config["ml_lag_transforms"]:
            windows = [int(x) for x in str(config["ml_lt_windows"]).replace(";", ",").split(",") if x.strip()]
            names = {"rolling_mean": "RollingMean", "rolling_std": "RollingStd", "rolling_min": "RollingMin",
                     "rolling_max": "RollingMax"}
            for t in config["ml_lag_transforms"]:
                if t in names:
                    lt_items += [f"lt.{names[t]}(window_size={wn})" for wn in windows]
                elif t == "seasonal_rolling_mean":
                    lt_items += [f"lt.SeasonalRollingMean(season_length={season}, window_size={wn})" for wn in windows]
                elif t == "expanding_mean":
                    lt_items.append("lt.ExpandingMean()")
                elif t == "expanding_std":
                    lt_items.append("lt.ExpandingStd()")
                elif t == "ewm_mean":
                    lt_items.append(f"lt.ExponentiallyWeightedMean(alpha={config['ml_ewm_alpha']})")
        diffs = [1] * config["diff_first"] + [season] * (config["diff_seasonal"] and season > 1)
        lags = [int(x) for x in str(config["ml_lags"]).replace(";", ",").split(",") if x.strip()]
        lines += ["", "# 3. mlforecast: one global regression model on engineered features",
                  "mlf = MLForecast(", f"{INDENT}models={{"]
        lines += [f"{INDENT * 2}{s['alias']!r}: {_ml_expr(s)[1]}," for s in ml]
        lines += [f"{INDENT}}},", f"{INDENT}freq={freq!r},", f"{INDENT}lags={lags},"]
        if lt_items:
            lines.append(f"{INDENT}lag_transforms={{{config['ml_lt_lag']}: [{', '.join(lt_items)}]}},")
        if config["ml_date_features"]:
            lines.append(f"{INDENT}date_features={config['ml_date_features']},")
        if diffs:
            lines.append(f"{INDENT}target_transforms=[Differences({diffs})],")
        lines.append(")")
        if "multi_step" in config["modes"]:
            lines.append(f"cv_ml = mlf.cross_validation(df=df, h=H, n_windows=N_WINDOWS, step_size=STEP, refit={config['refit']})")
        if "multi_output" in config["modes"]:
            lines.append("cv_ml_direct = mlf.cross_validation(df=df, h=H, n_windows=N_WINDOWS, step_size=STEP, max_horizon=H)")
        if "one_step" in config["modes"]:
            lines.append("cv_ml_1 = mlf.cross_validation(df=df, h=1, n_windows=(N_WINDOWS - 1) * STEP + H, step_size=1, refit=False)")
        lines += ["# Conformal intervals: mlforecast backtests itself (refit=False) and uses the errors",
                  f"mlf.fit(df, prediction_intervals=PredictionIntervals(n_windows={max(w, 2)}, h=H))",
                  "fc_ml = mlf.predict(h=H, level=LEVELS)"]

    if nn:
        lines += ["", "# 4. neuralforecast: one global network (multi-output: h=H outputs at once)",
                  "nf = NeuralForecast(models=["]
        lines += [f"{INDENT}{_nn_expr(s, 'H', config, levels)}," for s in nn]
        local = config["nn_local_scaler"]
        # Early stopping and Auto searches need a validation stretch (neuralforecast refuses val_size=0).
        val = ", val_size=H" if _needs_val(nn) else ""
        lines += [f"], freq={freq!r}" + (f", local_scaler_type={local!r})" if local != "none" else ")")]
        if val:
            lines.append("# val_size=H: early stopping / the Auto search check the last H training periods")
        lines += [f"cv_nn = nf.cross_validation(df=df, n_windows=N_WINDOWS, step_size=STEP{val})",
                  f"nf.fit(df=df{val})", "fc_nn = nf.predict()"]
        rec = [s for s in nn if s["model"] in ("LSTM", "GRU", "RNN")]
        if rec and "multi_step" in config["modes"]:
            rec_val = ", val_size=H" if _needs_val(rec) else ""
            lines += ["", "# Multi-step (recursive) networks: recurrent=True feeds predictions back in",
                      "nf_rec = NeuralForecast(models=["]
            lines += [f"{INDENT}{_nn_expr(s, 'H', config, levels, recurrent=True)}," for s in rec]
            lines += [f"], freq={freq!r})",
                      f"cv_nn_rec = nf_rec.cross_validation(df=df, n_windows=N_WINDOWS, step_size=STEP{rec_val})"]

    lines += ["", "# 5. Score: mean absolute error per model (backtest)",
              "def mae(cv):",
              f"{INDENT}models = [c for c in cv.columns if c not in ('unique_id', 'ds', 'cutoff', 'y') and '-lo-' not in c and '-hi-' not in c]",
              f"{INDENT}return {{m: (cv['y'] - cv[m]).abs().mean() for m in models}}",
              ""]
    for name in ("cv_stats", "cv_ml", "cv_nn"):
        if (name == "cv_stats" and stats and "multi_step" in config["modes"]) or \
           (name == "cv_ml" and ml and "multi_step" in config["modes"]) or (name == "cv_nn" and nn):
            lines.append(f"print({name!r}, mae({name}))")
    if not libs:
        lines.append("# (no models selected)")
    return "\n".join(lines) + "\n"
