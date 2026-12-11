"""
Run tab: preset (Light / Robust), backtest settings, which horizon
strategies to run, and the Run button.
"""

import streamlit as st

from src import features, pipeline, preprocessing
from src.data_loader import DataError
from src.models import CATALOG
from src.settings import METRICS, MODE_HELP, MODES, PRESETS
from ui import brand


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
                   help="MASE: below 1 beats in-sample seasonal naive. sMAPE copes with zeros better than MAPE.")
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
    if config["conformal_intervals"] and config["n_windows"] < 2 and "one_step" not in config["modes"]:
        st.warning("Conformal intervals need at least 2 backtest windows; with 1 window they will be empty.")
    libs = {CATALOG[m["model"]].library for m in models} | ({"statsforecast"} if config["include_benchmark"] else set())
    try:
        max_lag = max(features.parse_lags(config["ml_lags"])) if "mlforecast" in libs else 1
        if "mlforecast" in libs:
            features.lag_transforms(config)
        preprocessing.check_enough_data(int(df.groupby("unique_id").size().min()), config, libs, max_lag)
    except (ValueError, DataError) as e:
        return str(e)
    for problem in st.session_state.get("_param_problems", []):
        st.warning(problem)
    return None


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
