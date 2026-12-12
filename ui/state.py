"""
Session-state helpers.

Every setting is stored in st.session_state under the same key used in
DEFAULT_CONFIG, so loading a JSON config is just writing its values into
session_state. Models live in `st.session_state.model_specs`, a list of
{"uid", "model", "alias", "params"}; each hyperparameter widget has the key
"<uid>__<param>".
"""

import uuid

import streamlit as st

from src import config_io
from src.models import CATALOG
from src.models.params import clean_params
from src.settings import DEFAULT_CONFIG, DEFAULT_DATE_FEATURES, DEFAULT_MODELS, FREQUENCIES

ALIAS = "__alias"


def init_state() -> None:
    """Fill session_state with default settings on first run."""
    for key, value in DEFAULT_CONFIG.items():
        st.session_state.setdefault(key, list(value) if isinstance(value, list) else value)
    if "model_specs" not in st.session_state:
        models, _ = config_io.validate_models(DEFAULT_MODELS)
        set_models(models)


def current_config() -> dict:
    """Collect the current settings from session_state."""
    return {key: st.session_state[key] for key in DEFAULT_CONFIG}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _widget_key(uid: str, name: str) -> str:
    return f"{uid}__{name}"


def _new_uid() -> str:
    return "m" + uuid.uuid4().hex[:8]


def set_models(models: list[dict]) -> None:
    """Replace the model list and (re)initialise every widget key."""
    for spec in st.session_state.get("model_specs", []):
        for key in [k for k in st.session_state if str(k).startswith(spec["uid"] + "__")]:
            del st.session_state[key]
    st.session_state.model_specs = []
    for m in models:
        add_model(m["model"], m["alias"], m["params"])


def add_model(model: str, alias: str, params: dict | None = None) -> str:
    info = CATALOG[model]
    params, _ = clean_params(info, params or {})
    taken = {s["alias"] for s in st.session_state.get("model_specs", [])}
    alias = config_io.unique_alias(alias or model, taken)
    uid = _new_uid()
    st.session_state.setdefault("model_specs", []).append({"uid": uid, "model": model, "alias": alias,
                                                           "params": params})
    st.session_state[_widget_key(uid, ALIAS)] = alias
    for name, value in params.items():
        st.session_state[_widget_key(uid, name)] = value
    return uid


def remove_model(uid: str) -> None:
    st.session_state.model_specs = [s for s in st.session_state.model_specs if s["uid"] != uid]


def duplicate_model(uid: str) -> None:
    spec = next(s for s in st.session_state.model_specs if s["uid"] == uid)
    sync_models()
    add_model(spec["model"], f"{spec['alias']}_copy", dict(spec["params"]))


def sync_models() -> None:
    """Copy widget values back into the specs (aliases are kept unique)."""
    taken = set()
    for spec in st.session_state.model_specs:
        info = CATALOG[spec["model"]]
        for p in info.params:
            key = _widget_key(spec["uid"], p.name)
            if key in st.session_state:
                spec["params"][p.name] = st.session_state[key]
        alias = str(st.session_state.get(_widget_key(spec["uid"], ALIAS), spec["alias"])).strip()
        spec["alias"] = config_io.unique_alias(alias or spec["model"], taken)
        taken.add(spec["alias"])


def model_list() -> list[dict]:
    """Specs without the UI uid: what the pipeline, config files and codegen use."""
    sync_models()
    out, problems = [], []
    for spec in st.session_state.model_specs:
        params, warnings = clean_params(CATALOG[spec["model"]], spec["params"])
        problems += warnings
        out.append({"model": spec["model"], "alias": spec["alias"], "params": params})
    st.session_state._param_problems = problems
    return out


# ---------------------------------------------------------------------------
# Frequency / dataset changes
# ---------------------------------------------------------------------------
def apply_frequency_defaults(freq_label: str) -> None:
    """Reset season length, horizon, lags and calendar features to sensible values."""
    _, season, horizon = FREQUENCIES[freq_label]
    st.session_state.season_length = season
    st.session_state.horizon = horizon
    st.session_state.ml_lags = f"1, {season}" if season > 1 else "1, 2, 3"
    st.session_state.ml_date_features = list(DEFAULT_DATE_FEATURES[freq_label])
    st.session_state.ml_lt_windows = f"3, {season}" if season > 3 else "3"


def sync_with_data(signature: str, inferred_label: str, n_series: int = 1) -> None:
    """
    When a new dataset is loaded, select its inferred frequency, clear old results
    and pick the ranking metric: MASE for many series, because RMSE (in the data's
    units) averaged across series lets the biggest series decide the ranking.
    """
    if st.session_state.get("_data_signature") != signature:
        st.session_state._data_signature = signature
        for key in ("results", "narrative", "chat"):
            st.session_state.pop(key, None)
        st.session_state.freq_label = inferred_label
        apply_frequency_defaults(inferred_label)
        st.session_state.rank_metric = "MASE" if n_series > 1 else DEFAULT_CONFIG["rank_metric"]


def load_config_file() -> None:
    """Callback: read the uploaded JSON and push its values into session_state."""
    file = st.session_state.get("config_upload")
    if file is None:
        return
    try:
        config, models, warnings = config_io.from_json(file.getvalue())
    except ValueError as e:
        st.session_state._config_message = ("error", f"Could not load config: {e}")
        return
    st.session_state.update(config)
    if models:
        set_models(models)
    shown = warnings[:6] + ([f"...and {len(warnings) - 6} more."] if len(warnings) > 6 else [])
    msg = "Config loaded." + (" " + " ".join(shown) if shown else "")
    st.session_state._config_message = ("warning" if warnings else "success", msg)
