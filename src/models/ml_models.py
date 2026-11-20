"""
mlforecast: gradient boosting / tree models trained on engineered features
(lags, calendar features, differenced target). Forecasts are recursive:
each predicted value becomes a lag for the next step.
"""

import pandas as pd
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from sklearn.ensemble import RandomForestRegressor

from src import features
from src.settings import FREQUENCIES, RANDOM_SEED


def build_models(config: dict) -> dict:
    """Create the selected regressors, keyed by the name shown in results."""
    builders = {
        "LightGBM": lambda: LGBMRegressor(n_estimators=200, learning_rate=0.05,
                                          min_child_samples=5, random_state=RANDOM_SEED,
                                          verbosity=-1),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED),
    }
    return {name: builders[name]() for name in config["ml_models"]}


def _engine(config: dict) -> MLForecast:
    return MLForecast(
        models=build_models(config),
        freq=FREQUENCIES[config["freq_label"]][0],
        lags=features.parse_lags(config["ml_lags"]),
        date_features=features.date_features(config["freq_label"]),
        target_transforms=features.target_transforms(config["ml_difference"]),
    )


def backtest(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Rolling-origin cross-validation. Returns unique_id, ds, cutoff, y, <model columns>."""
    h = config["horizon"]
    return _engine(config).cross_validation(df=df, n_windows=config["n_windows"], h=h, step_size=h)


def forecast(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Fit on all data and forecast `horizon` future periods."""
    engine = _engine(config)
    engine.fit(df)
    return engine.predict(h=config["horizon"])
