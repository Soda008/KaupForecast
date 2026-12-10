"""
App-wide constants and defaults.

Everything that is a "magic value" (frequency options, horizon strategies,
presets, default settings, sample datasets) lives here so the rest of the
code can import it.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

# Nixtla libraries expect a long dataframe with these three columns.
ID_COL, DATE_COL, TARGET_COL = "unique_id", "ds", "y"
SINGLE_SERIES_ID = "series_1"  # used when the data has no series-id column

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Frequency handling
# label -> (pandas/Nixtla frequency alias, default season length, default horizon)
# ---------------------------------------------------------------------------
FREQUENCIES = {
    "Hourly": ("h", 24, 24),
    "Daily": ("D", 7, 14),
    "Weekly": ("W", 52, 8),
    "Monthly": ("MS", 12, 12),
    "Quarterly": ("QS", 4, 8),
    "Yearly": ("YS", 1, 5),
}

# ---------------------------------------------------------------------------
# Horizon strategies (the handout's "three horizons" cheat sheet)
# ---------------------------------------------------------------------------
MODES = {
    "one_step": "One step (h=1, real data)",
    "multi_step": "Multi-step (recursive)",
    "multi_output": "Multi-output (direct)",
}
MODE_HELP = {
    "one_step": "Predict 1 period ahead, then slide forward using the real value. "
                "cross_validation(h=1, step_size=1, refit=False). An easy test: you can't "
                "deploy it, because next period's real value isn't known yet.",
    "multi_step": "Predict h periods by feeding the model's own forecasts back in "
                  "(Ty = 1 reused h times). statsforecast forecast(h), mlforecast predict(h), "
                  "LSTM/GRU/RNN(recurrent=True), other networks: an h=1 model in a loop.",
    "multi_output": "Predict all h periods at once (Ty = h). mlforecast fit(max_horizon=h) "
                    "trains h models; networks output h values. Not available in statsforecast.",
}

METRICS = ["RMSE", "MAE", "MAPE", "sMAPE", "MASE"]
LOWER_IS_BETTER = set(METRICS)

TRANSFORMS = ["none", "log", "log1p", "boxcox"]
NN_SCALERS = ["standard", "robust", "minmax", "minmax1", "invariant", "revin", "identity"]

ML_DATE_FEATURES = ["year", "quarter", "month", "week", "dayofyear", "day", "dayofweek", "hour"]
ML_LAG_TRANSFORMS = {
    "rolling_mean": "Rolling mean",
    "rolling_std": "Rolling std",
    "rolling_min": "Rolling min",
    "rolling_max": "Rolling max",
    "seasonal_rolling_mean": "Seasonal rolling mean",
    "expanding_mean": "Expanding mean",
    "expanding_std": "Expanding std",
    "ewm_mean": "Exponentially weighted mean",
}

# Calendar features that make sense for each frequency (used as defaults).
DEFAULT_DATE_FEATURES = {
    "Hourly": ["hour", "dayofweek"],
    "Daily": ["dayofweek", "month"],
    "Weekly": ["month"],
    "Monthly": ["month"],
    "Quarterly": ["quarter"],
    "Yearly": [],
}

# ---------------------------------------------------------------------------
# Presets: Light keeps Streamlit Cloud (about 1 GB RAM) responsive,
# Robust is for a laptop when you want trustworthy numbers.
# ---------------------------------------------------------------------------
PRESETS = {
    "Light": {"n_windows": 3, "n_seeds": 1, "nn_steps_scale": 1.0, "auto_samples": 3},
    "Robust": {"n_windows": 10, "n_seeds": 5, "nn_steps_scale": 3.0, "auto_samples": 10},
}

# ---------------------------------------------------------------------------
# Default configuration. These keys are exactly what gets saved to / loaded
# from a JSON config file (plus "models", the list of model specs).
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "preset": "Light",
    "freq_label": "Monthly",
    "season_length": 12,
    "horizon": 12,
    "n_windows": 3,
    "step_size": 0,              # 0 = same as the horizon (non-overlapping windows)
    "refit": True,               # refit stats/ML models at every backtest window
    "modes": ["one_step", "multi_step", "multi_output"],
    "levels": [80, 95],
    "model_intervals": True,     # model-based intervals where a model has them
    "conformal_intervals": True, # conformal intervals for every model
    "conformal_method": "distribution",
    "transform": "none",
    "boxcox_auto": True,
    "boxcox_lambda": 0.5,
    "diff_first": False,
    "diff_seasonal": False,
    "nn_local_scaler": "none",
    "ml_lags": "1, 12",
    "ml_lag_transforms": [],
    "ml_lt_lag": 1,
    "ml_lt_windows": "3, 12",
    "ml_ewm_alpha": 0.5,
    "ml_date_features": ["month"],
    "exog_cols": [],
    "exog_lag": 0,               # 0 = same as the horizon
    "include_benchmark": True,
    "n_seeds": 1,
    "rank_metric": "RMSE",
}

DEFAULT_MODELS = [
    {"model": "AutoARIMA", "alias": "AutoARIMA", "params": {}},
    {"model": "AutoETS", "alias": "AutoETS", "params": {}},
    {"model": "LightGBM", "alias": "LightGBM", "params": {}},
    {"model": "LSTM", "alias": "LSTM", "params": {}},
]

BENCHMARK_ALIAS = "Benchmark (SeasonalNaive)"

# ---------------------------------------------------------------------------
# Real sample datasets shipped in data/ (no synthetic data).
# id_col is set for panel (many-series) datasets.
# ---------------------------------------------------------------------------
SAMPLE_DATASETS = {
    "Airline Passengers (monthly, 1949-1960)": {
        "file": "airline_passengers.csv",
        "date_col": "Month",
        "value_col": "Passengers",
        "description": "Classic Box & Jenkins dataset: monthly international "
                       "airline passengers (thousands).",
    },
    "Hospitality Employees (monthly, 1990-2018)": {
        "file": "HospitalityEmployees.csv",
        "date_col": "Date",
        "value_col": "Employees",
        "description": "Monthly employees (thousands) in leisure & hospitality.",
    },
    "US GDP (quarterly, 1950-2023)": {
        "file": "US_gdp.csv",
        "date_col": "DATE",
        "value_col": "GDP",
        "description": "U.S. nominal GDP, billions of dollars (FRED series GDP).",
    },
    "Electricity & Gas Production (monthly, 1939-2026)": {
        "file": "FRED_electricity_gas_production_monthly.csv",
        "date_col": "observation_date",
        "value_col": "IPG2211A2N",
        "description": "Industrial production index for electric & gas utilities "
                       "(2017=100, not seasonally adjusted). FRED series IPG2211A2N.",
    },
    "US Retail Sales (monthly, 1992-2026)": {
        "file": "FRED_retail_sales_monthly.csv",
        "date_col": "observation_date",
        "value_col": "RSXFSN",
        "description": "Retail trade & food services sales, millions of dollars "
                       "(not seasonally adjusted, holiday spikes). FRED series RSXFSN.",
    },
    "Bike Sharing Rentals (daily, 2011-2012)": {
        "file": "UCI_bike_sharing_daily.csv",
        "date_col": "dteday",
        "value_col": "cnt",
        "description": "Capital Bikeshare (Washington, D.C.) total daily rentals, with weather "
                       "columns (temp, hum, windspeed) you can use as exogenous features. "
                       "UCI Machine Learning Repository (CC BY 4.0).",
    },
    "Bike Sharing: casual vs registered (daily panel, 2 series)": {
        "file": "UCI_bike_sharing_daily.csv",
        "date_col": "dteday",
        "value_col": None,  # reshaped: one series per rider type
        "melt": {"value_vars": ["casual", "registered"], "id_name": "rider_type",
                 "value_name": "rentals",
                 # weather/calendar columns are shared by both series; `cnt` is left
                 # out on purpose (it is casual + registered, so it would leak the answer)
                 "keep": ["holiday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]},
        "description": "The same real UCI file reshaped into two series (casual and registered "
                       "riders), to try many-series forecasting with one global ML/neural model.",
    },
}
