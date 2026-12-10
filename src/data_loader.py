"""
Data loading: read a CSV (uploaded or sample) into a raw pandas DataFrame and
guess which columns hold the dates, the values and (optionally) series ids.

Nothing here reshapes the data for modeling; that is preprocessing.py's job.
"""

import warnings

import pandas as pd

from src.settings import DATA_DIR, SAMPLE_DATASETS


class DataError(Exception):
    """Raised for any problem with the user's data. The message is shown in the UI."""


def read_csv(file) -> pd.DataFrame:
    """Read a CSV from a path or file-like object, with friendly error messages."""
    try:
        df = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty.")
    except pd.errors.ParserError as e:
        raise DataError(f"Could not parse the file as CSV: {e}")
    except UnicodeDecodeError:
        raise DataError("The file is not a text CSV (could not decode it). "
                        "Make sure you uploaded a .csv file.")
    except Exception as e:  # anything else (permissions, etc.)
        raise DataError(f"Could not read the file: {e}")

    if df.empty:
        raise DataError("The file has a header but no rows.")
    if df.shape[1] < 2:
        raise DataError("The file needs at least two columns: a date column and a value column.")
    return df


def load_sample(name: str) -> tuple[pd.DataFrame, dict]:
    """
    Load one of the bundled sample datasets. Returns (raw dataframe, metadata).
    Panel samples are reshaped from wide (one column per series) to long.
    """
    if name not in SAMPLE_DATASETS:
        raise DataError(f"Unknown sample dataset: {name}")
    meta = dict(SAMPLE_DATASETS[name])
    raw = read_csv(DATA_DIR / meta["file"])
    melt = meta.get("melt")
    if melt:
        raw = raw.melt(id_vars=[meta["date_col"], *melt.get("keep", [])], value_vars=melt["value_vars"],
                       var_name=melt["id_name"], value_name=melt["value_name"])
        meta["value_col"], meta["id_col"] = melt["value_name"], melt["id_name"]
    return raw, meta


def _date_parse_rate(series: pd.Series) -> float:
    """Share of values in a column that can be read as dates (0 to 1)."""
    if pd.api.types.is_numeric_dtype(series):
        return 0.0  # plain numbers (e.g. 2018, 0.5) are not treated as dates
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed.notna().mean()


def guess_date_column(df: pd.DataFrame) -> str | None:
    """Return the first column where at least 90% of values parse as dates."""
    for col in df.columns:
        if _date_parse_rate(df[col]) >= 0.9:
            return col
    return None


def guess_value_column(df: pd.DataFrame, exclude: str | None = None) -> str | None:
    """Return the first numeric column that is not the date column."""
    for col in df.columns:
        if col != exclude and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def guess_id_column(df: pd.DataFrame, exclude: tuple = ()) -> str | None:
    """A text column with a handful of repeated values looks like a series id (e.g. 'team')."""
    for col in df.columns:
        if col in exclude or pd.api.types.is_numeric_dtype(df[col]):
            continue
        n = df[col].nunique()
        if 1 < n <= max(2, len(df) // 10):
            return col
    return None


def numeric_columns(df: pd.DataFrame, exclude: tuple = ()) -> list[str]:
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
