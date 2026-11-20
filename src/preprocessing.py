"""
Data preprocessing: turn a raw two-column table into the clean, regular,
single-series dataframe that all three Nixtla libraries expect:

    unique_id | ds (datetime) | y (float)
"""

import warnings

import pandas as pd

from src.data_loader import DataError
from src.settings import DATE_COL, FREQUENCIES, ID_COL, SERIES_ID, TARGET_COL

MIN_ROWS = 20  # anything shorter is not worth forecasting


def to_nixtla_format(raw: pd.DataFrame, date_col: str, value_col: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Pick the date and value columns, clean them, and return (df, notes).
    `notes` is a list of human-readable messages about what was cleaned.
    """
    if date_col == value_col:
        raise DataError("The date column and the value column must be different.")
    for col in (date_col, value_col):
        if col not in raw.columns:
            raise DataError(f"Column '{col}' was not found in the data.")

    notes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = pd.to_datetime(raw[date_col], errors="coerce")
    y = pd.to_numeric(raw[value_col], errors="coerce")

    if ds.notna().mean() < 0.9:
        raise DataError(f"Column '{date_col}' does not look like dates "
                        f"(only {ds.notna().mean():.0%} of values could be read as dates).")
    if y.notna().mean() < 0.9:
        raise DataError(f"Column '{value_col}' does not look numeric "
                        f"(only {y.notna().mean():.0%} of values are numbers).")

    df = pd.DataFrame({DATE_COL: ds, TARGET_COL: y.astype(float)})

    bad_rows = df[DATE_COL].isna().sum()
    if bad_rows:
        notes.append(f"Dropped {bad_rows} rows with unreadable dates.")
    df = df.dropna(subset=[DATE_COL])

    missing_y = df[TARGET_COL].isna().sum()
    if missing_y:
        notes.append(f"{missing_y} missing or non-numeric values will be filled by interpolation.")

    dupes = df[DATE_COL].duplicated().sum()
    if dupes:
        notes.append(f"Found {dupes} duplicate dates; their values were averaged.")
        df = df.groupby(DATE_COL, as_index=False)[TARGET_COL].mean()

    df = df.sort_values(DATE_COL).reset_index(drop=True)
    if len(df) < MIN_ROWS:
        raise DataError(f"Only {len(df)} usable rows. At least {MIN_ROWS} are needed.")
    if df[TARGET_COL].nunique() <= 1:
        raise DataError("The value column is constant; there is nothing to forecast.")
    return df, notes


def infer_frequency_label(ds: pd.Series) -> str:
    """Guess which of the FREQUENCIES labels fits the dates best."""
    alias = pd.infer_freq(ds) if len(ds) >= 3 else None
    if alias:
        a = alias.upper()
        for prefix, label in [("H", "Hourly"), ("D", "Daily"), ("B", "Daily"), ("W", "Weekly"),
                              ("M", "Monthly"), ("Q", "Quarterly"), ("Y", "Yearly"), ("A", "Yearly")]:
            if a.startswith(prefix):
                return label
    # Irregular dates: fall back on the typical gap between observations.
    days = ds.diff().median() / pd.Timedelta(days=1)
    if days < 1:
        return "Hourly"
    if days < 4:
        return "Daily"
    if days < 20:
        return "Weekly"
    if days < 60:
        return "Monthly"
    if days < 200:
        return "Quarterly"
    return "Yearly"


def resample_to_frequency(df: pd.DataFrame, freq_label: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Put the series on a regular grid at the chosen frequency.
    - Several observations per period are averaged (e.g. daily -> monthly).
    - Empty periods are filled by linear interpolation.
    Returns (df with unique_id/ds/y, notes).
    """
    alias = FREQUENCIES[freq_label][0]
    notes = []
    before = len(df)
    series = df.set_index(DATE_COL)[TARGET_COL].resample(alias).mean()

    missing = int(series.isna().sum())
    if missing:
        share = missing / len(series)
        notes.append(f"{missing} empty {freq_label.lower()} periods were filled by interpolation.")
        if share > 0.2:
            notes.append(f"Warning: {share:.0%} of periods were empty. "
                         f"Is '{freq_label}' the right frequency for this data?")
        series = series.interpolate().bfill().ffill()
    if len(series) < before:
        notes.append(f"Aggregated {before} rows into {len(series)} {freq_label.lower()} periods (mean).")

    out = series.reset_index()
    out.insert(0, ID_COL, SERIES_ID)
    if len(out) < MIN_ROWS:
        raise DataError(f"After converting to {freq_label} data only {len(out)} periods remain. "
                        f"At least {MIN_ROWS} are needed; try a finer frequency.")
    return out, notes


def min_training_length(config: dict, max_lag: int) -> int:
    """How many observations each backtest window needs for training."""
    needs = [10]
    if config["stats_models"]:
        needs.append(2 * config["season_length"] + 1)
    if config["ml_models"]:
        needs.append(max_lag + 10)
    if config["neural_models"]:
        needs.append(config["nn_input_size"] + config["horizon"])
    return max(needs)


def check_enough_data(n_rows: int, config: dict, max_lag: int) -> None:
    """Raise DataError if the series is too short for the chosen horizon/windows."""
    test_len = config["horizon"] * config["n_windows"]
    train_len = n_rows - test_len
    needed = min_training_length(config, max_lag)
    if train_len < needed:
        raise DataError(
            f"Not enough data: {n_rows} periods, and backtesting holds out "
            f"{config['horizon']} x {config['n_windows']} = {test_len}, leaving {train_len} "
            f"for training, but the selected models need at least {needed}. "
            "Lower the horizon, the number of windows, the season length, the ML lags, "
            "or the neural input size.")
