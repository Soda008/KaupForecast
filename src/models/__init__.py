"""
One module per Nixtla library. Every module exposes the same three functions:

    build_models(config)   -> model objects
    backtest(df, config)   -> cross-validation dataframe
    forecast(df, config)   -> future forecast dataframe

LIBRARIES maps a display name to (module, config key holding its model list),
so the pipeline can loop over libraries without caring which one it is.
"""

from src.models import ml_models, neural_models, stats_models

LIBRARIES = {
    "statsforecast": (stats_models, "stats_models"),
    "mlforecast": (ml_models, "ml_models"),
    "neuralforecast": (neural_models, "neural_models"),
}
