"""
statsforecast: classical statistical models (ARIMA, exponential smoothing,
seasonal naive). Each model is fit separately on the single series.
"""

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

from src.settings import FREQUENCIES


def build_models(config: dict) -> list:
    """Create the selected statsforecast model objects."""
    m = config["season_length"]
    builders = {
        "AutoARIMA": lambda: AutoARIMA(season_length=m),
        "AutoETS": lambda: AutoETS(season_length=m),
        "SeasonalNaive": lambda: SeasonalNaive(season_length=m),
    }
    return [builders[name]() for name in config["stats_models"]]


def _engine(config: dict) -> StatsForecast:
    freq = FREQUENCIES[config["freq_label"]][0]
    return StatsForecast(models=build_models(config), freq=freq, n_jobs=1)


def backtest(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Rolling-origin cross-validation. Returns unique_id, ds, cutoff, y, <model columns>."""
    h = config["horizon"]
    return _engine(config).cross_validation(df=df, h=h, n_windows=config["n_windows"], step_size=h)


def forecast(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Fit on all data and forecast `horizon` future periods."""
    return _engine(config).forecast(df=df, h=config["horizon"])
