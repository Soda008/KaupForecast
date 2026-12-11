"""
Learn tab: the three-horizons cheat sheet, how the intervals work (including
how mlforecast computes conformal intervals), and documentation links for
every model in the app.
"""

import pandas as pd
import streamlit as st

from src.models import LIBRARIES
from ui import plain_english

CHEAT_SHEET = pd.DataFrame({
    "": ["One step (Ty = 1, real data)", "Multi-step (own forecasts fed back)", "Multi-output (Ty = h at once)"],
    "StatsForecast": ["cross_validation(h=1, step_size=1, refit=False)", "fit + predict(h) = forecast(df, h)",
                      "not available"],
    "MLForecast": ["cross_validation(h=1, step_size=1, refit=False)", "predict(h) (default)",
                   "fit(max_horizon=h): h models"],
    "NeuralForecast": ["h=1 on the model", "LSTM(recurrent=True); MLP: an h=1 model in a loop",
                       "LSTM(h, input_size): 1 network, h outputs"],
})

TRAINED = pd.DataFrame({
    "": ["One step", "Multi-step", "Multi-output"],
    "StatsForecast": ["1 model, fit once", "1 model, fit once", "not available"],
    "MLForecast": ["1 model, fit once", "1 model, fit once, lags rolled forward", "h models, one per step ahead"],
    "NeuralForecast": ["1 network (h=1), fit once", "1 network, fit once (recurrent, or h=1 in a loop)",
                       "1 network, h outputs"],
})

CONFORMAL = """
**Model-based intervals** come from the model's own assumptions: ARIMA/ETS error variance in
statsforecast (`level=[80, 95]`), or a probabilistic loss for networks (`MQLoss`,
`DistributionLoss('Normal')`). They are only as good as those assumptions.

**Conformal intervals** make no assumption about the model: they look at how wrong the model
actually was in the backtest. **How mlforecast does it** (`PredictionIntervals(n_windows, h, method)`):

1. When you call `fit(df, prediction_intervals=PredictionIntervals(n_windows=3, h=12))`, mlforecast
   first runs its own `cross_validation(n_windows=3, h=12, refit=False)`.
2. For every window and every step ahead k = 1..h it stores the **conformity score**
   |y - ŷ| (the absolute error).
3. At `predict(h, level=[80, 95])`, for step k it takes the n scores s₁..sₙ for that step and either
   - `conformal_distribution` (default): builds 2n candidates ŷ − sᵢ and ŷ + sᵢ and takes their
     α/2 and 1 − α/2 quantiles, or
   - `conformal_error`: ŷ ± the level-quantile of the scores.

Because the scores are per step, the band widens with the horizon exactly as fast as the model's real
errors grew. statsforecast (`ConformalIntervals`) and neuralforecast (`PredictionIntervals`) use the same idea.

**In this app** the same recipe is applied to the backtest that was already run, for every model, library
and strategy, in the original units (after undoing any transform). `tests/test_conformal.py` checks that
it reproduces mlforecast's own intervals exactly. To score the intervals honestly, each backtest window's
interval is built only from the *other* windows' errors (leave-one-window-out), so a window never sees its
own error. With n windows each step has only n scores, so high levels such as 95% need many windows to be
reliable. Use the Robust preset or more windows.
"""

LINKS = {
    "Nixtla docs home": "https://nixtlaverse.nixtla.io/",
    "StatsForecast": "https://nixtlaverse.nixtla.io/statsforecast/index.html",
    "MLForecast": "https://nixtlaverse.nixtla.io/mlforecast/index.html",
    "NeuralForecast": "https://nixtlaverse.nixtla.io/neuralforecast/docs/getting-started/introduction.html",
    "utilsforecast (scoring)": "https://nixtlaverse.nixtla.io/utilsforecast/losses.html",
    "mlforecast prediction intervals": "https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/prediction_intervals.html",
    "statsforecast conformal prediction": "https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/conformalprediction.html",
    "neuralforecast uncertainty quantification": "https://nixtlaverse.nixtla.io/neuralforecast/docs/tutorials/uncertainty_quantification.html",
    "mlforecast target transforms": "https://nixtlaverse.nixtla.io/mlforecast/target_transforms.html",
    "mlforecast lag transforms": "https://nixtlaverse.nixtla.io/mlforecast/lag_transforms.html",
    "neuralforecast losses": "https://nixtlaverse.nixtla.io/neuralforecast/losses.pytorch.html",
    "neuralforecast scalers": "https://nixtlaverse.nixtla.io/neuralforecast/common.scalers.html",
    "Course repository (Dr. Jahangiry)": "https://github.com/PJalgotrader/Deep_forecasting-USU",
    "Forecasting: Principles and Practice (FPP3)": "https://otexts.com/fpp3/",
}


def render() -> None:
    st.subheader("Cheat sheet: three horizons x three packages")
    st.caption("Tx = values in, Ty = values out. One step ahead is the easy test; you can't deploy it, "
               "since next period's real value isn't there yet.")
    st.dataframe(CHEAT_SHEET, hide_index=True, width="stretch")
    st.markdown("**How many models get trained?** (one series, horizon h)")
    st.dataframe(TRAINED, hide_index=True, width="stretch")
    st.caption("Multi-step vs multi-output is about what the model learned to output (Ty = 1 reused h times, "
               "or Ty = h at once), not how often it trains. Many series: statsforecast fits one model per "
               "series; mlforecast and neuralforecast train one global model.")
    plain_english.button("learn_horizons", "the three horizon strategies (one step, multi-step, multi-output)",
                         CHEAT_SHEET.to_markdown(index=False) + "\n\n" + TRAINED.to_markdown(index=False))

    st.subheader("Prediction intervals: model-based vs conformal")
    st.markdown(CONFORMAL)
    plain_english.button("learn_intervals", "model-based vs conformal prediction intervals", CONFORMAL)

    st.subheader("Metrics")
    st.markdown("""
- **RMSE / MAE**: error in the data's units (RMSE punishes big misses more).
- **MAPE**: percentage error; breaks when the data has zeros (those periods are skipped here).
- **sMAPE**: symmetric percentage error, bounded 0-200; copes with zeros better.
- **MASE**: MAE divided by the in-sample MAE of a seasonal naive forecast. Below 1 means better than
  seasonal naive; comparable across series of different scales.
""")

    st.subheader("Documentation for every model")
    for lib, module in LIBRARIES.items():
        with st.expander(f"{lib} ({len(module.CATALOG)} models)"):
            rows = [f"- [{name}]({info.docs}): {info.description}" for name, info in module.CATALOG.items()]
            st.markdown("\n".join(rows))

    st.subheader("Links")
    st.markdown("\n".join(f"- [{name}]({url})" for name, url in LINKS.items()))
