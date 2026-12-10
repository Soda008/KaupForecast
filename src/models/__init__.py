"""
One module per Nixtla library. Every module exposes the same interface:

    CATALOG                                   {model name: ModelInfo}
    backtest(df, specs, config, mode, ctx)    -> long backtest dataframe (or None)
    forecast(df, specs, config, mode, ctx)    -> long future forecast dataframe (or None)

A "spec" is one model the user added: {"model": "LightGBM", "alias": "LGBM_deep",
"params": {...}}. The same model can be added many times under different aliases.
"""

from src.models import ml_models, neural_models, stats_models

LIBRARIES = {
    "statsforecast": stats_models,
    "mlforecast": ml_models,
    "neuralforecast": neural_models,
}

CATALOG = {name: info for module in LIBRARIES.values() for name, info in module.CATALOG.items()}


def library_of(model_name: str) -> str:
    return CATALOG[model_name].library
