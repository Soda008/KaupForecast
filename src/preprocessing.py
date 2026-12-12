"""
Data preprocessing: turn a raw table into the clean, regular dataframe that
all three Nixtla libraries expect:

    unique_id | ds (datetime) | y (float) | [exogenous columns...]

One series or many: with a series-id column, every series is cleaned and
resampled on its own.
"""

import warnings

import pandas as pd

from src.data_loader import DataError
from src.settings import DATE_COL, FREQUENCIES, ID_COL, SINGLE_SERIES_ID, TARGET_COL

MIN_ROWS = 20  # anything shorter is not worth forecasting


def to_nixtla_format(raw: pd.DataFrame, date_col: str, value_col: str, id_col: str | None = None,
                     exog_cols: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """
    Pick the columns, clean them, and return (df, notes).
    `notes` is a list of human-readable messages about what was cleaned.
    """
    exog_cols = [c for c in (exog_cols or []) if c not in (date_col, value_col, id_col)]
    if date_col == value_col:
        raise DataError("The date column and the value column must be different.")
    for col in (date_col, value_col, id_col, *exog_cols):
        if col is not None and col not in raw.columns:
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

    df = pd.DataFrame({
        ID_COL: raw[id_col].astype(str) if id_col else SINGLE_SERIES_ID,
        DATE_COL: ds,
        TARGET_COL: y.astype(float),
    })
    for col in exog_cols:
        df[col] = pd.to_numeric(raw[col], errors="coerce")

    bad_rows = df[DATE_COL].isna().sum()
    if bad_rows:
        notes.append(f"Dropped {bad_rows} rows with unreadable dates.")
    df = df.dropna(subset=[DATE_COL])

    missing_y = df[TARGET_COL].isna().sum()
    if missing_y:
        notes.append(f"{missing_y} missing or non-numeric values will be filled by interpolation.")

    dupes = df.duplicated([ID_COL, DATE_COL]).sum()
    if dupes:
        notes.append(f"Found {dupes} duplicate dates; their values were averaged.")
        df = df.groupby([ID_COL, DATE_COL], as_index=False).mean(numeric_only=True)

    df = df.sort_values([ID_COL, DATE_COL]).reset_index(drop=True)
    if df.groupby(ID_COL).size().max() < MIN_ROWS:
        raise DataError(f"Only {df.groupby(ID_COL).size().max()} usable rows per series. "
                        f"At least {MIN_ROWS} are needed.")
    if df.groupby(ID_COL)[TARGET_COL].nunique().max() <= 1:
        raise DataError("The value column is constant; there is nothing to forecast.")
    return df, notes


SUB_HOURLY = {"min", "T", "s", "S", "ms", "L", "us", "U", "ns", "N"}  # minutes and finer


def _label_from_alias(alias: str) -> str | None:
    """
    Map a pandas frequency alias to a FREQUENCIES label, or None if it doesn't
    fit one cleanly. Case matters: 'ms' is milliseconds but 'MS' is month start,
    and 'min' (minutes) must not be read as Monthly. Business variants (B, BME,
    BQS, ...) map to their period; multiples like '2D' or '3MS' return None so the
    typical gap between dates decides instead.
    """
    base = alias.split("-")[0]  # drop anchors such as W-SUN or QS-OCT
    if not base or base[0].isdigit() or base in SUB_HOURLY:
        return None
    if base in ("h", "H", "BH", "CBH"):
        return "Hourly"
    if base in ("D", "B", "C"):
        return "Daily"
    period = base.lstrip("BC")[:1]  # BMS -> M, BQE -> Q, CBMS -> M
    return {"W": "Weekly", "M": "Monthly", "Q": "Quarterly", "Y": "Yearly", "A": "Yearly"}.get(period)


def infer_frequency_label(ds: pd.Series) -> str:
    """Guess which of the FREQUENCIES labels fits the dates best."""
    ds = pd.Series(ds).drop_duplicates().sort_values()
    alias = pd.infer_freq(ds) if len(ds) >= 3 else None
    label = _label_from_alias(alias) if alias else None
    if label:
        return label
    # Irregular dates: fall back on the typical gap between observations.
    days = ds.diff().median() / pd.Timedelta(days=1)
    for limit, label in [(1, "Hourly"), (4, "Daily"), (20, "Weekly"), (60, "Monthly"), (200, "Quarterly")]:
        if days < limit:
            return label
    return "Yearly"


def resample_to_frequency(df: pd.DataFrame, freq_label: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Put every series on a regular grid at the chosen frequency.
    - Several observations per period are averaged (e.g. daily -> monthly).
    - Empty periods are filled by linear interpolation.
    - Series that end up too short are dropped (with a note).
    """
    alias = FREQUENCIES[freq_label][0]
    notes, frames = [], []
    value_cols = [c for c in df.columns if c not in (ID_COL, DATE_COL)]
    total_missing = total_periods = 0
    for uid, part in df.groupby(ID_COL, sort=True):
        before = len(part)
        series = part.set_index(DATE_COL)[value_cols].resample(alias).mean()
        missing = int(series[TARGET_COL].isna().sum())
        total_missing += missing
        total_periods += len(series)
        series = series.interpolate().bfill().ffill()
        if len(series) < before:
            notes.append(f"{uid}: aggregated {before} rows into {len(series)} {freq_label.lower()} periods (mean).")
        if len(series) < MIN_ROWS:
            notes.append(f"Dropped series '{uid}': only {len(series)} periods (need {MIN_ROWS}).")
            continue
        out = series.reset_index()
        out.insert(0, ID_COL, uid)
        frames.append(out)

    if not frames:
        raise DataError(f"After converting to {freq_label} data no series has at least {MIN_ROWS} "
                        "periods; try a finer frequency.")
    if total_missing:
        share = total_missing / total_periods
        notes.append(f"{total_missing} empty {freq_label.lower()} periods were filled by linear interpolation "
                     "(a straight line between the values on either side). Note: a filled gap inside the "
                     "backtest's test periods borrows slightly from the next real value, so scores there are a "
                     "touch optimistic. This is standard practice and only matters if the gaps are large.")
        if share > 0.2:
            notes.append(f"Warning: {share:.0%} of periods were empty. "
                         f"Is '{freq_label}' the right frequency for this data?")
    return pd.concat(frames, ignore_index=True), notes


def min_training_length(config: dict, libraries: set[str], max_lag: int, nn_rows: int = 0) -> int:
    """
    How many observations each backtest window needs for training.
    `nn_rows`: the most any chosen network needs (input size + output length
    + validation, see neural_models.rows_needed).
    """
    needs = [10]
    if "statsforecast" in libraries:
        needs.append(2 * config["season_length"] + 1)
    if "mlforecast" in libraries:
        needs.append(max_lag + 10)
    if "neuralforecast" in libraries:
        needs.append(nn_rows or 3 * config["horizon"])
    return max(needs)


def check_enough_data(n_rows: int, config: dict, libraries: set[str], max_lag: int, nn_rows: int = 0) -> None:
    """Raise DataError if the shortest series is too short for the chosen horizon/windows."""
    step = config["step_size"] or config["horizon"]
    test_len = (config["n_windows"] - 1) * step + config["horizon"]
    extra = (config["exog_lag"] or config["horizon"]) if config["exog_cols"] else 0
    extra += (1 if config["diff_first"] else 0) + (config["season_length"] if config["diff_seasonal"] else 0)
    train_len = n_rows - test_len - extra
    needed = min_training_length(config, libraries, max_lag, nn_rows)
    if train_len < needed:
        raise DataError(
            f"Not enough data: the shortest series has {n_rows} periods. Backtesting holds out "
            f"{test_len} (windows and horizon) and the features/differencing use {extra}, leaving "
            f"{train_len} for training, but the selected models need at least {needed}. "
            "Lower the horizon, the number of windows, the step size, the season length, "
            "the ML lags or the neural input size.")
