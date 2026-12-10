"""
Check that src/intervals.py reproduces mlforecast's own conformal intervals
(PredictionIntervals) exactly, for both of its methods.

Run:  python -m pytest tests   (or: python tests/test_conformal.py)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.utils import PredictionIntervals
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import intervals  # noqa: E402
from src.models.common import wide_to_long  # noqa: E402

warnings.filterwarnings("ignore")


def _airline():
    df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "airline_passengers.csv")
    df.columns = ["ds", "y"]
    df["ds"] = pd.to_datetime(df["ds"])
    df["unique_id"] = "airline"
    return df


def _engine():
    return MLForecast(models={"LR": LinearRegression()}, freq="MS", lags=[1, 12])


def test_matches_mlforecast():
    df, levels = _airline(), [80, 95]
    for method in ("conformal_distribution", "conformal_error"):
        reference = _engine().fit(df, prediction_intervals=PredictionIntervals(n_windows=3, h=12, method=method))
        reference = reference.predict(12, level=levels)
        # mlforecast scores a backtest trained once (refit=False), windows of h steps.
        cv = _engine().cross_validation(df, n_windows=3, h=12, step_size=12, refit=False)
        cv = wide_to_long(cv, ["LR"], levels).assign(mode="multi_step")
        fc = wide_to_long(_engine().fit(df).predict(12), ["LR"], levels).assign(mode="multi_step")
        _, ours = intervals.add_conformal(cv, fc, levels, method.split("_")[1])
        ours = ours.sort_values("ds")
        for lv in levels:
            for side in ("lo", "hi"):
                assert np.allclose(ours[f"conf_{side}_{lv}"], reference[f"LR-{side}-{lv}"]), (method, side, lv)


if __name__ == "__main__":
    test_matches_mlforecast()
    print("OK: conformal intervals match mlforecast exactly.")
