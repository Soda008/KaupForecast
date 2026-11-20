"""
Save and reload model configurations as JSON.

A config holds only modeling choices (frequency, horizon, models, model
settings), not the data, so the same config can be reused on any dataset.
"""

import json

from src.settings import (DEFAULT_CONFIG, FREQUENCIES, METRICS, ML_MODELS,
                          NEURAL_MODELS, STATS_MODELS)

# Allowed choices for list/option settings.
ALLOWED = {
    "freq_label": list(FREQUENCIES),
    "rank_metric": METRICS,
    "stats_models": STATS_MODELS,
    "ml_models": ML_MODELS,
    "neural_models": NEURAL_MODELS,
}


def to_json(config: dict) -> str:
    """Serialize only the known config keys."""
    return json.dumps({k: config[k] for k in DEFAULT_CONFIG}, indent=2)


def from_json(text: str | bytes) -> tuple[dict, list[str]]:
    """
    Parse a JSON config. Unknown keys are ignored; missing or invalid values
    fall back to defaults. Returns (config, warnings). Raises ValueError if the
    text is not a JSON object at all.
    """
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"Not valid JSON: {e}")
    if not isinstance(raw, dict):
        raise ValueError("The config file must contain a JSON object ({...}).")

    config, warnings = dict(DEFAULT_CONFIG), []
    for key, default in DEFAULT_CONFIG.items():
        if key not in raw:
            warnings.append(f"'{key}' missing, using default {default!r}.")
            continue
        value = raw[key]
        if not _is_valid(key, value, default):
            warnings.append(f"'{key}' has an invalid value {value!r}, using default {default!r}.")
            continue
        config[key] = value
    return config, warnings


def _is_valid(key: str, value, default) -> bool:
    """Type and range check for a single config value."""
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool) and value >= 1
    if isinstance(default, list):
        return isinstance(value, list) and all(v in ALLOWED[key] for v in value)
    if key in ALLOWED:
        return value in ALLOWED[key]
    return isinstance(value, type(default))
