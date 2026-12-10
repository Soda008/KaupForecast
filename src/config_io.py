"""
Save and reload configurations as JSON.

A config holds only modeling choices (frequency, horizon, transforms,
features, the list of models with their aliases and hyperparameters), not the
data, so the same config can be reused on any dataset.
"""

import json
import re

from src.models import CATALOG
from src.models.params import clean_params
from src.settings import (DEFAULT_CONFIG, FREQUENCIES, METRICS, ML_DATE_FEATURES, ML_LAG_TRANSFORMS,
                          MODES, NN_SCALERS, PRESETS, TRANSFORMS)

# Allowed choices for option / list settings.
CHOICES = {
    "preset": list(PRESETS),
    "freq_label": list(FREQUENCIES),
    "rank_metric": METRICS,
    "transform": TRANSFORMS,
    "conformal_method": ["distribution", "error"],
    "nn_local_scaler": ["none", *NN_SCALERS[:3], "robust-iqr", "boxcox"],
}
LIST_CHOICES = {
    "modes": list(MODES),
    "ml_lag_transforms": list(ML_LAG_TRANSFORMS),
    "ml_date_features": ML_DATE_FEATURES,
}
ZERO_ALLOWED = {"step_size", "exog_lag"}
ALIAS_RE = re.compile(r"^[A-Za-z0-9_ ().+\-]{1,40}$")


def to_json(config: dict, models: list[dict]) -> str:
    """Serialize the known config keys plus the model list."""
    out = {k: config[k] for k in DEFAULT_CONFIG}
    out["models"] = [{"model": m["model"], "alias": m["alias"], "params": m["params"]} for m in models]
    return json.dumps(out, indent=2)


def from_json(text: str | bytes) -> tuple[dict, list[dict], list[str]]:
    """
    Parse a JSON config. Unknown keys are ignored; missing or invalid values
    fall back to defaults. Returns (config, models, warnings). Raises ValueError
    if the text is not a JSON object at all.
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
        if not is_valid(key, raw[key], default):
            warnings.append(f"'{key}' has an invalid value {raw[key]!r}, using default {default!r}.")
            continue
        config[key] = raw[key]

    models, model_warnings = validate_models(raw.get("models", []))
    return config, models, warnings + model_warnings


def is_valid(key: str, value, default) -> bool:
    """Type and range check for a single config value."""
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        low = 0 if key in ZERO_ALLOWED else 1
        return isinstance(value, int) and not isinstance(value, bool) and value >= low
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if key == "levels":
        return (isinstance(value, list) and value and
                all(isinstance(v, int) and 50 <= v <= 99 for v in value))
    if key == "exog_cols":
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    if key in LIST_CHOICES:
        return isinstance(value, list) and all(v in LIST_CHOICES[key] for v in value)
    if key in CHOICES:
        return value in CHOICES[key]
    return isinstance(value, type(default))


def validate_models(items) -> tuple[list[dict], list[str]]:
    """Drop unknown models, clean hyperparameters and make aliases unique."""
    models, warnings, seen = [], [], set()
    if not isinstance(items, list):
        return [], ["'models' must be a list; no models loaded."]
    for item in items:
        if not isinstance(item, dict) or item.get("model") not in CATALOG:
            warnings.append(f"Skipped unknown model entry: {item!r}.")
            continue
        info = CATALOG[item["model"]]
        params, param_warnings = clean_params(info, item.get("params") or {})
        warnings += param_warnings
        alias = unique_alias(str(item.get("alias") or info.name), seen)
        if alias != item.get("alias"):
            warnings.append(f"Model alias {item.get('alias')!r} renamed to {alias!r}.")
        seen.add(alias)
        models.append({"model": info.name, "alias": alias, "params": params})
    return models, warnings


def unique_alias(alias: str, taken: set) -> str:
    """Make an alias valid and unique: 'LightGBM' -> 'LightGBM_2' if taken."""
    alias = re.sub(r"[^A-Za-z0-9_ ().+\-]", "_", alias.strip())[:40] or "model"
    if alias not in taken:
        return alias
    i = 2
    while f"{alias}_{i}" in taken:
        i += 1
    return f"{alias}_{i}"
