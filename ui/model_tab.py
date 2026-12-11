"""
Model tab: horizon, the list of models (each with its own alias and
hyperparameters, the same model can be added many times), ML features,
network settings, prediction intervals, and "Show me the code".
"""

import streamlit as st

from src import codegen
from src.models import CATALOG, LIBRARIES
from src.models.params import Param
from src.settings import ML_DATE_FEATURES, ML_LAG_TRANSFORMS
from ui import state
from ui.tooltips import TIPS

LIB_DOCS = {
    "statsforecast": "https://nixtlaverse.nixtla.io/statsforecast/index.html",
    "mlforecast": "https://nixtlaverse.nixtla.io/mlforecast/index.html",
    "neuralforecast": "https://nixtlaverse.nixtla.io/neuralforecast/docs/getting-started/introduction.html",
}


def _param_widget(param: Param, key: str) -> None:
    help_text = param.help or None
    if param.kind == "bool":
        st.checkbox(param.display, key=key, help=help_text)
    elif param.kind == "choice":
        st.selectbox(param.display, list(param.options), key=key, help=help_text)
    elif param.kind == "int_list":
        st.text_input(param.display, key=key, help=help_text)
    elif param.kind == "int":
        st.number_input(param.display, min_value=int(param.min) if param.min is not None else None,
                        max_value=int(param.max) if param.max is not None else None,
                        step=int(param.step or 1), key=key, help=help_text)
    else:
        st.number_input(param.display, min_value=float(param.min) if param.min is not None else None,
                        max_value=float(param.max) if param.max is not None else None,
                        step=float(param.step or 0.1), format="%g", key=key, help=help_text)


def _add_model_panel() -> None:
    st.markdown("**Add a model**")
    c1, c2, c3, c4 = st.columns([1.1, 1.5, 1.4, 0.8])
    lib = c1.selectbox("Library", list(LIBRARIES), key="add_lib")
    names = list(LIBRARIES[lib].CATALOG)
    model = c2.selectbox("Model", names, key="add_model",
                         format_func=lambda n: n + ("  (auto search)" if CATALOG[n].is_auto else ""))
    alias = c3.text_input("Alias (custom name)", value="", placeholder=model, key="add_alias",
                          help="Give each model a unique name, e.g. LGBM_deep vs LGBM_shallow.")
    c4.write("")
    c4.write("")
    if c4.button("Add", type="primary", width="stretch", help=TIPS["add_model"]):
        state.add_model(model, alias.strip() or model)
        st.rerun()
    info = CATALOG[model]
    tags = []
    if info.native_intervals:
        tags.append("model-based intervals")
    if info.supports_exog:
        tags.append("exogenous features")
    if info.is_auto:
        tags.append("automatic hyperparameter search")
    st.caption(f"{info.description} " + (f"_Supports: {', '.join(tags)}._ " if tags else "")
               + f"[📖 {model} documentation]({info.docs})")


def _models_list() -> None:
    specs = st.session_state.model_specs
    if not specs:
        st.warning("No models yet. Add at least one above.")
        return
    st.markdown(f"**Your models ({len(specs)})**: expand one to rename it or change its hyperparameters.")
    for spec in list(specs):
        info = CATALOG[spec["model"]]
        uid = spec["uid"]
        label = f"{st.session_state.get(f'{uid}{state.ALIAS}', spec['alias'])}  ·  {info.name}  ·  {info.library}"
        with st.expander(label):
            top = st.columns([2, 3, 1, 1])
            top[0].text_input("Alias", key=f"{uid}{state.ALIAS}")
            top[1].markdown(f"{info.description}  \n[📖 Documentation]({info.docs})")
            top[2].button("Duplicate", key=f"dup_{uid}", on_click=state.duplicate_model, args=(uid,), width="stretch",
                          help=TIPS["duplicate_model"])
            top[3].button("Remove", key=f"rm_{uid}", on_click=state.remove_model, args=(uid,), width="stretch",
                          help=TIPS["remove_model"])
            if not info.params:
                st.caption("This model has no hyperparameters.")
                continue
            cols = st.columns(4)
            for i, param in enumerate(info.params):
                with cols[i % 4]:
                    _param_widget(param, f"{uid}__{param.name}")


def _ml_features() -> None:
    with st.expander("ML features (mlforecast)", expanded=False):
        st.caption("mlforecast turns the series into a table of features for regression models. "
                   "[Lag transforms docs](https://nixtlaverse.nixtla.io/mlforecast/lag_transforms.html) · "
                   "[Feature engineering guide](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/lag_transforms_guide.html)")
        c = st.columns(3)
        c[0].text_input("Lags", key="ml_lags", help="Comma-separated, e.g. 1, 2, 12: y[t-1], y[t-2], y[t-12].")
        c[1].multiselect("Calendar (date) features", ML_DATE_FEATURES, key="ml_date_features")
        c[2].number_input("Exogenous lag (0 = horizon)", min_value=0, max_value=1000, key="exog_lag",
                          help="How far exogenous columns (chosen under 🧩 Columns) are shifted. "
                               "Must be at least the horizon so their future values are known.")
        c = st.columns(4)
        c[0].multiselect("Lag transforms", list(ML_LAG_TRANSFORMS), key="ml_lag_transforms",
                         format_func=ML_LAG_TRANSFORMS.get,
                         help="Rolling / expanding statistics computed on a lag of y.")
        c[1].number_input("...computed on lag", min_value=1, max_value=1000, key="ml_lt_lag")
        c[2].text_input("Window sizes", key="ml_lt_windows", help="For rolling transforms, e.g. 3, 12.")
        c[3].number_input("EWM alpha", min_value=0.01, max_value=1.0, step=0.05, key="ml_ewm_alpha")
        st.caption("Target differencing for ML models is set in the Data & EDA tab (Transformations).")


def _interval_settings() -> None:
    with st.expander("Prediction intervals", expanded=False):
        c = st.columns(4)
        c[0].multiselect("Levels (%)", [50, 68, 80, 90, 95, 99], key="levels")
        c[1].checkbox("Model-based intervals", key="model_intervals",
                      help="statsforecast models with native intervals; networks trained with a "
                           "probabilistic loss (MQLoss / Normal / StudentT).")
        c[2].checkbox("Conformal intervals (all models)", key="conformal_intervals",
                      help="Built from the backtest errors, the same way as mlforecast's PredictionIntervals.")
        c[3].selectbox("Conformal method", ["distribution", "error"], key="conformal_method",
                       help="mlforecast's two methods; 'distribution' is its default.")
        st.caption("Conformal intervals need at least 2 backtest windows (more windows = more reliable; "
                   "with n windows the widest level they can reach is limited). See the Learn tab for how "
                   "mlforecast computes them. "
                   "[mlforecast PredictionIntervals](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/prediction_intervals.html) · "
                   "[statsforecast ConformalIntervals](https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/conformalprediction.html) · "
                   "[neuralforecast uncertainty](https://nixtlaverse.nixtla.io/neuralforecast/docs/tutorials/uncertainty_quantification.html)")
        if not st.session_state.levels:
            st.session_state.levels = [80, 95]


def render(dataset: dict | None) -> None:
    c = st.columns(3)
    c[0].number_input("Forecast horizon (h)", min_value=1, max_value=1000, key="horizon",
                      help="How many periods ahead to forecast.")
    c[1].number_input("Network seeds", min_value=1, max_value=20, key="n_seeds",
                      help="Train each network with several random seeds and report the median and range "
                           "(network variability). The Robust preset sets 5.")
    c[2].markdown(" ".join(f"[{lib} docs]({url})" for lib, url in LIB_DOCS.items()))

    _add_model_panel()
    st.divider()
    _models_list()
    st.divider()
    _ml_features()
    _interval_settings()

    with st.expander("Show me the code"):
        st.caption("Python that reproduces the current settings with the Nixtla libraries, ready for a notebook.")
        if dataset is None:
            st.info("Load data first.")
        else:
            config, models = state.current_config(), state.model_list()
            code = codegen.generate(config, models, dataset)
            st.code(code, language="python")
            st.download_button("Download .py", code, "nixtla_forecast.py", "text/x-python", help=TIPS["download_code"])
