"""
Feature engineering for the machine-learning models (mlforecast).

Statistical and neural models work on the raw series, but tree models need
explicit features. mlforecast builds them for us from these settings:
  - lags:            past values of y (y[t-1], y[t-12], ...)
  - date features:   calendar info such as month or day of week
  - target transform: differencing, so trees can follow a trend
"""

from mlforecast.target_transforms import Differences

# Calendar features that make sense for each frequency.
DATE_FEATURES = {
    "Hourly": ["hour", "dayofweek"],
    "Daily": ["dayofweek", "month"],
    "Weekly": ["month"],
    "Monthly": ["month"],
    "Quarterly": ["quarter"],
    "Yearly": [],
}


def parse_lags(text: str) -> list[int]:
    """Turn '1, 12' into [1, 12]. Raises ValueError with a readable message."""
    try:
        lags = sorted({int(part) for part in str(text).replace(";", ",").split(",") if part.strip()})
    except ValueError:
        raise ValueError(f"Lags must be whole numbers separated by commas, got '{text}'.")
    if not lags or lags[0] < 1:
        raise ValueError("Enter at least one lag, and every lag must be 1 or more.")
    return lags


def date_features(freq_label: str) -> list[str]:
    """Calendar features for the given frequency label."""
    return DATE_FEATURES.get(freq_label, [])


def target_transforms(difference: bool) -> list:
    """First-differencing of y (undone automatically when predicting)."""
    return [Differences([1])] if difference else []
