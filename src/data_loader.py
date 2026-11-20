"""
Data loading: read a CSV (uploaded or sample) into a raw pandas DataFrame and
guess which columns hold the dates and the values.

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
    """Load one of the bundled sample datasets. Returns (raw dataframe, metadata)."""
    if name not in SAMPLE_DATASETS:
        raise DataError(f"Unknown sample dataset: {name}")
    meta = SAMPLE_DATASETS[name]
    return read_csv(DATA_DIR / meta["file"]), meta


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
