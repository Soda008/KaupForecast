"""
statsforecast: classical statistical models. One model is fitted per series.

Horizon strategies:
  one step     cross_validation(h=1, step_size=1, refit=False)
  multi-step   cross_validation(h=H) / forecast(h=H)   (statistical models are
               natively recursive)
  multi-output not available in statsforecast
"""

import pandas as pd
from statsforecast import StatsForecast
from statsforecast import models as sm

from src.models.common import backtest_plan, future_h, wide_to_long
from src.models.params import B, C, F, I, ModelInfo, resolve

DOCS = "https://nixtlaverse.nixtla.io/statsforecast/docs/models/{}.html"
CORE = "https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#{}"


def _m(ctx, p):
    """Season length: the model's own value if set (>0), else the app-wide one."""
    return p.get("season_length") or ctx["season_length"]


SEASON = I("season_length", 0, 0, 400, "0 = use the app-wide season length.")

CATALOG = {m.name: m for m in [
    ModelInfo("AutoARIMA", "statsforecast",
              "Searches ARIMA orders (p, d, q)(P, D, Q) automatically by information criterion.",
              DOCS.format("autoarima"),
              (SEASON, I("max_p", 5, 0, 10), I("max_q", 5, 0, 10), I("max_P", 2, 0, 5),
               I("max_Q", 2, 0, 5), I("max_d", 2, 0, 3), I("max_D", 1, 0, 2),
               C("ic", "aicc", ["aicc", "aic", "bic"], "Information criterion used to pick the model."),
               B("stepwise", True, "Stepwise search (faster) instead of trying every order."),
               B("seasonal", True)),
              lambda p, ctx: sm.AutoARIMA(**{**p, "season_length": _m(ctx, p)}),
              native_intervals=True, supports_exog=True),
    ModelInfo("ARIMA", "statsforecast",
              "ARIMA with orders you choose: (p, d, q) and seasonal (P, D, Q).",
              DOCS.format("arima"),
              (SEASON, I("p", 1, 0, 10), I("d", 1, 0, 2), I("q", 1, 0, 10),
               I("P", 0, 0, 5), I("D", 1, 0, 2), I("Q", 0, 0, 5),
               B("include_mean", True), B("include_drift", False)),
              lambda p, ctx: sm.ARIMA(order=(p["p"], p["d"], p["q"]),
                                      seasonal_order=(p["P"], p["D"], p["Q"]),
                                      season_length=_m(ctx, p), include_mean=p["include_mean"],
                                      include_drift=p["include_drift"]),
              native_intervals=True, supports_exog=True),
    ModelInfo("AutoETS", "statsforecast",
              "Exponential smoothing (error, trend, season) chosen automatically. "
              "Model code: Z = auto, A = additive, M = multiplicative, N = none.",
              DOCS.format("autoets"),
              (SEASON, C("model", "ZZZ", ["ZZZ", "ANN", "AAN", "AAA", "MNM", "MAM", "MAA", "ZZN", "ZNZ"]),
               B("damped", False, "Force a damped trend (if unchecked, the search decides).")),
              lambda p, ctx: sm.AutoETS(season_length=_m(ctx, p), model=p["model"],
                                        damped=True if p["damped"] else None),
              native_intervals=True),
    ModelInfo("AutoCES", "statsforecast", "Complex exponential smoothing, chosen automatically.",
              DOCS.format("autoces"), (SEASON, C("model", "Z", ["Z", "N", "S", "P", "F"])),
              lambda p, ctx: sm.AutoCES(season_length=_m(ctx, p), model=p["model"]),
              native_intervals=True),
    ModelInfo("AutoTheta", "statsforecast", "Theta family (standard, optimized, dynamic) chosen automatically.",
              DOCS.format("autotheta"),
              (SEASON, C("decomposition_type", "multiplicative", ["multiplicative", "additive"])),
              lambda p, ctx: sm.AutoTheta(season_length=_m(ctx, p),
                                          decomposition_type=p["decomposition_type"]),
              native_intervals=True),
    ModelInfo("Theta", "statsforecast", "Standard Theta method (M3 competition winner).",
              CORE.format("theta"), (SEASON,),
              lambda p, ctx: sm.Theta(season_length=_m(ctx, p)), native_intervals=True),
    ModelInfo("OptimizedTheta", "statsforecast", "Theta with an optimized theta parameter.",
              DOCS.format("optimizedtheta"), (SEASON,),
              lambda p, ctx: sm.OptimizedTheta(season_length=_m(ctx, p)), native_intervals=True),
    ModelInfo("DynamicOptimizedTheta", "statsforecast", "Dynamic optimized Theta.",
              DOCS.format("dynamicoptimizedtheta"), (SEASON,),
              lambda p, ctx: sm.DynamicOptimizedTheta(season_length=_m(ctx, p)),
              native_intervals=True),
    ModelInfo("MSTL", "statsforecast",
              "Multiple seasonal-trend decomposition (LOESS); the trend is forecast with AutoETS. "
              "Good for data with two seasonal cycles (e.g. hourly: daily + weekly).",
              CORE.format("mstl"),
              (SEASON, I("second_season", 0, 0, 10000, "Optional second seasonal period (0 = none).")),
              lambda p, ctx: sm.MSTL(season_length=[_m(ctx, p)] + ([p["second_season"]] if p["second_season"] else []),
                                     trend_forecaster=sm.AutoETS(model="ZZN")),
              native_intervals=True),
    ModelInfo("HoltWinters", "statsforecast", "Holt-Winters: level, trend and seasonality smoothing.",
              DOCS.format("holtwinters"),
              (SEASON, C("error_type", "A", ["A", "M"], "A = additive, M = multiplicative.")),
              lambda p, ctx: sm.HoltWinters(season_length=_m(ctx, p), error_type=p["error_type"]),
              native_intervals=True),
    ModelInfo("Holt", "statsforecast", "Holt's linear trend method (no seasonality).",
              DOCS.format("holt"), (SEASON, C("error_type", "A", ["A", "M"])),
              lambda p, ctx: sm.Holt(season_length=_m(ctx, p), error_type=p["error_type"]),
              native_intervals=True),
    ModelInfo("SimpleExponentialSmoothing", "statsforecast",
              "Simple exponential smoothing with a fixed smoothing parameter alpha.",
              DOCS.format("simpleexponentialsmoothing"),
              (F("alpha", 0.3, 0.01, 1.0, "Weight on the newest observation.", step=0.05),),
              lambda p, ctx: sm.SimpleExponentialSmoothing(alpha=p["alpha"])),
    ModelInfo("SeasonalExponentialSmoothing", "statsforecast",
              "Exponential smoothing applied separately to each season position.",
              DOCS.format("seasonalexponentialsmoothing"),
              (SEASON, F("alpha", 0.3, 0.01, 1.0, step=0.05)),
              lambda p, ctx: sm.SeasonalExponentialSmoothing(season_length=_m(ctx, p), alpha=p["alpha"])),
    ModelInfo("Naive", "statsforecast", "Repeats the last observed value.",
              CORE.format("naive"), (), lambda p, ctx: sm.Naive(), native_intervals=True),
    ModelInfo("SeasonalNaive", "statsforecast",
              "Repeats the value from one season ago. The usual benchmark to beat.",
              CORE.format("seasonalnaive"), (SEASON,),
              lambda p, ctx: sm.SeasonalNaive(season_length=_m(ctx, p)), native_intervals=True),
    ModelInfo("RandomWalkWithDrift", "statsforecast", "Last value plus the average historical change.",
              CORE.format("randomwalkwithdrift"), (),
              lambda p, ctx: sm.RandomWalkWithDrift(), native_intervals=True),
    ModelInfo("HistoricAverage", "statsforecast", "The mean of all history.",
              CORE.format("historicaverage"), (),
              lambda p, ctx: sm.HistoricAverage(), native_intervals=True),
    ModelInfo("WindowAverage", "statsforecast", "The mean of the last `window_size` values.",
              CORE.format("windowaverage"), (I("window_size", 3, 1, 1000),),
              lambda p, ctx: sm.WindowAverage(window_size=p["window_size"])),
    ModelInfo("SeasonalWindowAverage", "statsforecast",
              "Average of the same season position over the last `window_size` seasons.",
              CORE.format("seasonalwindowaverage"), (SEASON, I("window_size", 2, 1, 100)),
              lambda p, ctx: sm.SeasonalWindowAverage(season_length=_m(ctx, p), window_size=p["window_size"])),
    ModelInfo("AutoRegressive", "statsforecast", "A plain autoregressive AR(p) model.",
              DOCS.format("autoregressive"), (I("lags", 3, 1, 100, "Number of lags (p)."),),
              lambda p, ctx: sm.AutoRegressive(lags=p["lags"]), native_intervals=True,
              supports_exog=True),
    ModelInfo("CrostonClassic", "statsforecast",
              "Croston's method for intermittent demand (many zeros).",
              DOCS.format("crostonclassic"), (), lambda p, ctx: sm.CrostonClassic()),
    ModelInfo("ADIDA", "statsforecast", "Aggregate-disaggregate method for intermittent demand.",
              DOCS.format("adida"), (), lambda p, ctx: sm.ADIDA()),
]}


def build(spec: dict, ctx: dict):
    info = CATALOG[spec["model"]]
    model = info.builder(resolve(info, spec["params"]), ctx)
    model.alias = spec["alias"]
    return model


def _has_forward(cls) -> bool:
    """Models with a `forward` method can slide through the test set without refitting."""
    return any("forward" in base.__dict__ for base in cls.__mro__ if base.__name__ != "_TS")


def _engines(specs: list[dict], ctx: dict) -> list[tuple[StatsForecast, list[str], bool, bool]]:
    """
    statsforecast refuses `level=` if any model in an engine can't produce
    intervals, and refuses refit=False if any model lacks a `forward` method.
    So models are grouped by (wants intervals, can skip refits).
    Returns [(engine, aliases, with_levels, can_skip_refit), ...].
    """
    groups: dict[tuple[bool, bool], list] = {}
    for spec in specs:
        model = build(spec, ctx)
        wants = ctx["model_intervals"] and CATALOG[spec["model"]].native_intervals
        forward = _has_forward(type(model))
        groups.setdefault((wants, forward), []).append((spec, model))
    return [(StatsForecast(models=[m for _, m in g], freq=ctx["freq"], n_jobs=1),
             [s["alias"] for s, _ in g], with_levels, forward)
            for (with_levels, forward), g in groups.items()]


def _data(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    return df[["unique_id", "ds", "y", *ctx["exog_cols"]]]


def backtest(df: pd.DataFrame, specs: list[dict], config: dict, mode: str, ctx: dict) -> pd.DataFrame | None:
    if mode == "multi_output":
        return None  # not available in statsforecast
    plan = backtest_plan(mode, config)
    frames = []
    for engine, aliases, with_levels, can_skip in _engines(specs, ctx):
        wide = engine.cross_validation(
            df=_data(df, ctx), h=plan["h"], n_windows=plan["n_windows"], step_size=plan["step_size"],
            level=ctx["levels"] if with_levels else None,
            refit=plan["refit"] or not can_skip)  # models without `forward` must refit
        frames.append(wide_to_long(wide, aliases, ctx["levels"]))
    return pd.concat(frames, ignore_index=True)


def forecast(df: pd.DataFrame, specs: list[dict], config: dict, mode: str, ctx: dict) -> pd.DataFrame | None:
    if mode == "multi_output":
        return None
    h = future_h(mode, config)
    x_future = ctx["x_future"].groupby("unique_id").head(h) if ctx["exog_cols"] else None
    frames = []
    for engine, aliases, with_levels, _ in _engines(specs, ctx):
        wide = engine.forecast(df=_data(df, ctx), h=h, X_df=x_future,
                               level=ctx["levels"] if with_levels else None)
        frames.append(wide_to_long(wide, aliases, ctx["levels"]))
    return pd.concat(frames, ignore_index=True)
