"""
neuralforecast: deep learning models (LSTM, MLP) built on PyTorch.
Each model looks at the last `input_size` values and outputs all `horizon`
future values at once.
"""

import logging

import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import LSTM, MLP

from src.settings import FREQUENCIES, RANDOM_SEED

# Keep PyTorch Lightning from flooding the console.
for _name in ("pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric"):
    logging.getLogger(_name).setLevel(logging.ERROR)

# Quiet, CPU-only training (Streamlit Cloud has no GPU).
TRAINER_KWARGS = dict(accelerator="cpu", enable_progress_bar=False,
                      enable_model_summary=False, logger=False, enable_checkpointing=False)


def build_models(config: dict) -> list:
    """Create the selected neuralforecast model objects."""
    common = dict(h=config["horizon"], input_size=config["nn_input_size"],
                  max_steps=config["nn_max_steps"], scaler_type="standard",
                  random_seed=RANDOM_SEED, **TRAINER_KWARGS)
    builders = {
        "LSTM": lambda: LSTM(encoder_hidden_size=64, decoder_hidden_size=64, **common),
        "MLP": lambda: MLP(hidden_size=128, num_layers=2, **common),
    }
    return [builders[name]() for name in config["neural_models"]]


def _engine(config: dict) -> NeuralForecast:
    return NeuralForecast(models=build_models(config), freq=FREQUENCIES[config["freq_label"]][0])


def backtest(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Rolling-origin cross-validation. The networks are trained once on the data
    before the first window, then predict every window (refit=False keeps it fast).
    Returns unique_id, ds, cutoff, y, <model columns>.
    """
    return _engine(config).cross_validation(df=df, n_windows=config["n_windows"],
                                            step_size=config["horizon"])


def forecast(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Fit on all data and forecast `horizon` future periods."""
    engine = _engine(config)
    engine.fit(df=df)
    return engine.predict()
