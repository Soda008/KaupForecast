"""
App-wide constants and defaults.

Everything that is a "magic value" (frequency options, model lists, default
settings, sample datasets) lives here so the rest of the code can import it.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

# Nixtla libraries expect a long dataframe with these three columns.
ID_COL, DATE_COL, TARGET_COL = "unique_id", "ds", "y"
SERIES_ID = "series_1"  # this app forecasts a single series

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Frequency handling
# label -> (pandas/Nixtla frequency alias, default season length, default horizon)
# Data is always resampled to the chosen alias, so every model sees a
# clean, regular series.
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
# Models available in the UI (names must match the builders in src/models/)
# ---------------------------------------------------------------------------
STATS_MODELS = ["AutoARIMA", "AutoETS", "SeasonalNaive"]
ML_MODELS = ["LightGBM", "RandomForest"]
NEURAL_MODELS = ["LSTM", "MLP"]

METRICS = ["RMSE", "MAE", "MAPE", "sMAPE"]

# ---------------------------------------------------------------------------
# Default model configuration. These keys are exactly what gets saved to /
# loaded from a JSON config file.
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "freq_label": "Monthly",
    "season_length": 12,
    "horizon": 12,
    "n_windows": 3,
    "stats_models": ["AutoARIMA", "AutoETS", "SeasonalNaive"],
    "ml_models": ["LightGBM"],
    "neural_models": ["LSTM"],
    "ml_lags": "1, 12",
    "ml_difference": True,
    "nn_input_size": 24,
    "nn_max_steps": 200,
    "rank_metric": "RMSE",
}

# ---------------------------------------------------------------------------
# Real sample datasets shipped in data/ (no synthetic data).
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
        "description": "Capital Bikeshare (Washington, D.C.) total daily rentals. "
                       "UCI Machine Learning Repository (CC BY 4.0).",
    },
}
