"""
Run tab: preset (Light / Robust), backtest settings, which horizon
strategies to run, and the Run button.
"""

import streamlit as st

from src import features, intervals, pipeline, preprocessing
from src.data_loader import DataError
from src.models import CATALOG, neural_models
from src.models.params import resolve
from src.settings import METRICS, MODE_HELP, MODES, PRESETS
from ui import brand
from ui.eda_tab import SCALER_LEAK


def _apply_preset() -> None:
    p = PRESETS[st.session_state.preset]
    st.session_state.n_windows = p["n_windows"]
    st.session_state.n_seeds = p["n_seeds"]


def settings() -> None:
    c = st.columns([1.2, 1, 1, 1])
    c[0].radio("Preset", list(PRESETS), key="preset", horizontal=True, on_change=_apply_preset,
               help="Light: 3 windows, 1 seed, short training (fits Streamlit Cloud). "
                    "Robust: 10 windows, 5 network seeds, 3x training steps, more Auto trials (use a laptop).")
    c[1].slider("Backtest windows", 1, 50, key="n_windows",
                help="Rolling-origin cross-validation: more windows = a spread of errors instead of one lucky number.")
    c[2].number_input("Step between windows (0 = horizon)", min_value=0, max_value=1000, key="step_size",
                      help="Smaller than the horizon gives overlapping windows (more folds from the same data).")
    c[3].selectbox("Rank models by", METRICS, key="rank_metric",
                   help="MASE: below 1 beats in-sample seasonal naive; scale-free, so it is the default for "
                        "many series (RMSE/MAE averaged across series let the biggest series decide). "
                        "sMAPE copes with zeros better than MAPE.")
    c = st.columns([2, 1, 1])
    c[0].multiselect("Horizon strategies to run", list(MODES), key="modes", format_func=MODES.get)
    c[1].checkbox("Refit every window", key="refit",
                  help="statsforecast / mlforecast multi-step backtests: retrain at each window "
                       "(refit=True) or train once and slide (refit=False). Networks always train once.")
    c[2].checkbox("Seasonal naive benchmark", key="include_benchmark",
                  help="Always put seasonal naive on the board as the benchmark to beat.")
    with st.expander("What do the three strategies mean?"):
        for mode, label in MODES.items():
            st.markdown(f"**{label}.** {MODE_HELP[mode]}")
        st.caption("Same word, different model: both mlforecast and neuralforecast call multi-output 'direct'. "
                   "See the Learn tab for the full cheat sheet.")


def validate(df, config: dict, models: list[dict]) -> str | None:
    """Return an error message, or None if the run can go ahead."""
    if not models and not config["include_benchmark"]:
        return "Add at least one model in the Model tab."
    if not config["modes"]:
        return "Choose at least one horizon strategy."
    multi = [m for m in config["modes"] if m != "one_step"]
    if config["conformal_intervals"] and multi and config["levels"]:
        top = max(config["levels"])
        w, need = config["n_windows"], intervals.errors_needed(top)
        if w < 2:
            st.warning("Conformal intervals need at least 2 backtest windows; with 1 window they will be empty.")
        elif w < need:
            st.caption(f"ℹ️ Conformal intervals for multi-period forecasts are built from {w} past errors per step "
                       f"(one per window); a {top}% band needs at least {need} to be trustworthy. "
                       "More windows = better bands (and a longer run).")
    libs = {CATALOG[m["model"]].library for m in models} | ({"statsforecast"} if config["include_benchmark"] else set())
    try:
        max_lag = max(features.parse_lags(config["ml_lags"])) if "mlforecast" in libs else 1
        if "mlforecast" in libs:
            features.lag_transforms(config)
        nn_rows = max([neural_models.rows_needed(m, config, mode) for m in models
                       if CATALOG[m["model"]].library == "neuralforecast" for mode in config["modes"]], default=0)
        preprocessing.check_enough_data(int(df.groupby("unique_id").size().min()), config, libs, max_lag, nn_rows)
    except (ValueError, DataError) as e:
        return str(e)
    for problem in st.session_state.get("_param_problems", []) + double_differencing(config, models):
        st.warning(problem)
    if config["nn_local_scaler"] != "none" and "neuralforecast" in libs:
        st.warning(SCALER_LEAK, icon="⚠️")
    return None


def double_differencing(config: dict, models: list[dict]) -> list[str]:
    """
    Warnings for ARIMA models that difference a series the app has already
    differenced (Data & EDA > Transformations): differencing twice usually
    makes forecasts worse (over-differencing).
    """
    if not (config["diff_first"] or config["diff_seasonal"]):
        return []
    on = " and ".join(n for n, flag in (("first", config["diff_first"]), ("seasonal", config["diff_seasonal"])) if flag)
    out = []
    for m in models:
        if m["model"] == "ARIMA":
            p = resolve(CATALOG["ARIMA"], m["params"])
            again = []
            if config["diff_first"] and p["d"] > 0:
                again.append("d")
            if config["diff_seasonal"] and p["D"] > 0:
                again.append("D")
            if again:
                orders = ", ".join(f"{k}={p[k]}" for k in again)
                out.append(f"**{m['alias']}**: the app already applies {on} differencing, and this ARIMA "
                           f"differences again ({orders}), so the series is differenced twice. Set "
                           f"{' and '.join(again)} to 0 for this model in the Model tab, "
                           "or turn differencing off in Data & EDA.")
        elif m["model"] == "AutoARIMA":
            out.append(f"**{m['alias']}**: the app already applies {on} differencing, and AutoARIMA also "
                       "chooses its own (d and D), so it may difference twice. Set max_d / max_D to 0 for it in the "
                       "Model tab, or turn differencing off and let AutoARIMA decide.")
    return out


def work_summary(config: dict, models: list[dict]) -> str:
    n = len(pipeline.with_benchmark(models, config))
    nn = sum(CATALOG[m["model"]].library == "neuralforecast" for m in models)
    txt = (f"{n} models x {len(config['modes'])} strategies, {config['n_windows']} backtest windows "
           f"x horizon {config['horizon']}")
    if nn:
        txt += f"; {nn} network(s) x {config['n_seeds']} seed(s)"
    return txt


def run(df, config: dict, models: list[dict]) -> dict | None:
    with brand.loading("Forecasting... backtesting every model, then looking ahead."):
        bar = st.progress(0.0, text="Starting...")
        try:
            results = pipeline.run(df, models, config,
                                   progress=lambda f, msg: bar.progress(min(f, 1.0), text=msg))
        except (ValueError, DataError) as e:
            bar.empty()
            st.error(str(e))
            return None
        bar.empty()
    if results["cv"] is None:
        for lib, msg in results["errors"].items():
            st.warning(f"**{lib}** failed: {msg}")
        st.error("No model finished the backtest.")
        return None
    return results
