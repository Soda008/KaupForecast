# KaupForecast: Nixtla Forecasting App

A Streamlit app that compares forecasting models from all three Nixtla libraries
(**statsforecast**, **mlforecast**, **neuralforecast**) on one series or many, using
rolling-origin backtests, three horizon strategies, prediction intervals and an AI explanation.

**Live app:** https://kaupforecast.streamlit.app/

> **Please give the app a minute to start.** Streamlit Community Cloud puts apps to sleep when nobody has
> used them for a while. If you see *"This app has gone to sleep"*, click **"Yes, get this app back up!"**
> and wait about 1-2 minutes while it starts (PyTorch and the three Nixtla libraries take a moment to load).
> The first run of the models can also take a minute or two on the free hardware.

## For the grader (Track 2: Advanced Nixtla App)

**Where the template's modules went.** The course template
(`Lectures and codes/miscellaneous/nixtla/` in the course repo) has one module per Nixtla library (in
`full_pipeline/`) and a `streamlit_app.py` user interface. This app keeps that structure and extends it; the files are renamed and
grouped into folders as the project grew:

| Course template | This app | What was added |
|---|---|---|
| `df_statsforecast.py` | [`src/models/stats_models.py`](src/models/stats_models.py) | 22 models with every hyperparameter, rolling `cross_validation`, one-step and multi-step strategies, native intervals |
| `df_mlforecast.py` | [`src/models/ml_models.py`](src/models/ml_models.py) | 12 regressors, lags / lag transforms / date features ([`src/features.py`](src/features.py)), multi-output (`max_horizon`) |
| `df_neuralforecast.py` | [`src/models/neural_models.py`](src/models/neural_models.py) | 16 networks incl. Auto* search, all three strategies, several seeds per network |
| `streamlit_app.py` | [`app.py`](app.py) + [`ui/`](ui/) (one module per tab) | The user interface only; all modeling logic lives in `src/` |
| (in the template file) | [`src/data_loader.py`](src/data_loader.py), [`src/preprocessing.py`](src/preprocessing.py), [`src/evaluation.py`](src/evaluation.py), [`src/diagnostics.py`](src/diagnostics.py), [`src/pipeline.py`](src/pipeline.py) | Data loading, cleaning, backtest scoring and leaderboard, EDA statistics, and the run that ties the three libraries together |

The three library modules share one interface (`CATALOG`, `backtest(...)`, `forecast(...)`), described under
[Architecture](#architecture).

**AI key: not in `st.secrets`, on purpose.** The creativity menu suggests keeping the API key in
`st.secrets`. This app deliberately does not: a key in `st.secrets` on a public deployment would let every
visitor spend the owner's money. Instead each user pastes **their own** key in the AI Assistant tab. It is
held only in memory for that visitor's own session (Streamlit session state: never written to disk, the repo,
the server's secrets or the logs, and never shared with other visitors) and is gone when they click
**Forget key** or close the tab. So there is no key anywhere in the code or the repo,
which meets the same goal as `st.secrets` (no key in your code or repo) without sharing one. Everything
except the AI tab works without a key. See [AI assistant](#ai-assistant-optional).

## Features

The app is organised in tabs: **Data & EDA · Model · Run · Results · Diagnostics · AI Assistant · Report · Learn**.

**Understand the data**
- Bundled real datasets or your own CSV; optional series-id column for **many series** (one global ML/neural model)
- Automatic frequency detection with manual override; data resampled to a regular grid
- STL decomposition with trend/seasonality strength, seasonal plot, ACF/PACF
- ADF and KPSS tests with a plain-language verdict
- **Transformations** (log, log1p, Box-Cox, first and seasonal differencing, network scalers) with a before/after view,
  undone automatically on every forecast

**Control the model**
- 50 models: 22 statsforecast, 12 mlforecast, 16 neuralforecast (including Auto* models with optuna search)
- **Every hyperparameter** of every model is editable, and the same model can be added many times under
  **custom aliases** (e.g. `LGBM_shallow` vs `LGBM_deep`, `ARIMA_011_011` next to `AutoARIMA`)
- Picking a model shows a link to its **documentation page** on nixtlaverse.nixtla.io
- **Features** for ML models: lags, rolling/expanding/EWM lag transforms, calendar features, and
  **exogenous columns** from your file (shifted by at least the horizon so their future is known)
- **Show me the code**: Python that reproduces the current settings, ready for a notebook

**Evaluate honestly**
- Pick any of the **three horizon strategies** (handout cheat sheet): one step, multi-step (recursive),
  multi-output (direct)
- Rolling-origin cross-validation from 1 to 50 windows, adjustable step, refit or not
- Metrics: RMSE, MAE, MAPE, sMAPE, **MASE**; leaderboard with the spread across folds and a
  **seasonal naive benchmark** that is always on the board
- Residual diagnostics: residual plot, histogram, ACF, Ljung-Box test
- **Network variability**: train each network with several seeds; median forecast plus the seed range

**Show the uncertainty**
- **Model-based intervals** (statsforecast `level=`, networks with `MQLoss`/`DistributionLoss`) and
  **conformal intervals** for every model, **overlaid** on the same chart as soft shaded bands
- Backtest coverage of each interval type vs its promised level

**Go further**
- **AI Assistant** (bring your own key: Claude, OpenAI, Gemini, OpenRouter, Groq, Mistral or any OpenAI-compatible endpoint such as Ollama): an "explain these results" narrative and a chat about the results or forecasting in general
- **Printable report** in PDF (default), HTML, Word or Markdown, with the sections you choose
- **Light / Robust presets**: light defaults that fit Streamlit Cloud, robust settings for a laptop
- Save / reload every setting (including your models) as JSON

## How conformal intervals work (and how mlforecast does it)

mlforecast's `PredictionIntervals(n_windows, h)` runs its own backtest (`refit=False`), stores the absolute
error |y - ŷ| for every window and step ahead, and at prediction time builds the interval for step *k* from the
*n* errors at step *k* (`conformal_distribution`: quantiles of ŷ ± errors; `conformal_error`: ŷ ± the error
quantile). See the [mlforecast guide](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/prediction_intervals.html).

This app applies exactly that recipe to the backtest it already ran, for every library and strategy, in the
original units. `tests/test_conformal.py` checks it reproduces mlforecast's numbers exactly. Backtest coverage
is scored leave-one-window-out, so a window's interval never uses its own error. statsforecast
([ConformalIntervals](https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/conformalprediction.html)) and
neuralforecast ([uncertainty](https://nixtlaverse.nixtla.io/neuralforecast/docs/tutorials/uncertainty_quantification.html))
use the same idea. The Learn tab explains it in more detail.

## Architecture

```
Final_Project/
├── app.py                    # Streamlit entry point: start screen or top bar + tabs
├── requirements.txt
├── configs/                  # example saved settings (JSON)
├── data/                     # real sample datasets (CSV) + SOURCES.md
├── tests/
│   └── test_conformal.py     # our conformal intervals == mlforecast's
├── src/                      # all logic, no Streamlit code
│   ├── settings.py           # constants: frequencies, strategies, presets, defaults, datasets
│   ├── data_loader.py        # read CSV, guess date/value/id columns, DataError
│   ├── preprocessing.py      # clean → Nixtla format, per-series resampling, length checks
│   ├── transforms.py         # log / Box-Cox / differencing and their exact inverses
│   ├── features.py           # mlforecast lags, lag transforms, date features, exogenous lags
│   ├── models/
│   │   ├── params.py         # hyperparameter descriptions (drive widgets, validation, configs)
│   │   ├── common.py         # backtest windows per strategy, wide → long format
│   │   ├── stats_models.py   # statsforecast catalog + strategies
│   │   ├── ml_models.py      # mlforecast catalog + strategies
│   │   └── neural_models.py  # neuralforecast catalog + strategies + seeds
│   ├── pipeline.py           # transforms → every library × strategy → undo → seeds → conformal
│   ├── intervals.py          # conformal intervals + coverage
│   ├── evaluation.py         # metrics (incl. MASE) per fold + leaderboard
│   ├── diagnostics.py        # STL, ACF/PACF, ADF/KPSS, Ljung-Box
│   ├── plots.py              # Plotly figures (interactive)
│   ├── report_figures.py     # matplotlib figures (report)
│   ├── report.py             # PDF / HTML / Word / Markdown report
│   ├── codegen.py            # "Show me the code"
│   ├── ai.py                 # AI narrative + chat (Anthropic SDK, or OpenAI SDK for compatible providers)
│   └── config_io.py          # save/load JSON settings with validation
└── ui/                       # one module per tab, plus start screen, top bar, theme (brand), state, summary
```

Data flow:

```
CSV ─► data_loader ─► preprocessing ─► features (exog lags) ─► transforms
    ─► stats / ml / neural × {one step, multi-step, multi-output}   (backtest + forecast)
    ─► undo transforms ─► combine seeds ─► conformal intervals ─► evaluation ─► tabs, AI, report
```

Every library module exposes the same interface (`CATALOG`, `backtest(...)`, `forecast(...)`), and returns the
same long table (`unique_id, ds, cutoff, y, model, yhat, lo_80, hi_80, ...`), so results from any library and
strategy can be stacked and compared. If one library fails, the others still run and the app shows a warning.

## How the Nixtla packages fit together

| | statsforecast | mlforecast | neuralforecast |
|---|---|---|---|
| Approach | One statistical model per series | Regression models on engineered features | Neural networks on windows of the series |
| Many series | Fits one model per series | One global model | One global network |
| One step | `cross_validation(h=1, step_size=1, refit=False)` | same | `h=1` on the model |
| Multi-step | `forecast(h)` (native) | `predict(h)` (recursive) | `LSTM/GRU/RNN(recurrent=True)`; others: h=1 model in a loop |
| Multi-output | not available | `fit(max_horizon=h)`: h models | `h=H`: 1 network, h outputs |
| Intervals | native `level=` + conformal | conformal only | probabilistic loss + conformal |

## Run locally

Python 3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the test: `python tests/test_conformal.py`

### AI assistant (optional)

No key is stored in the app or on the server. In the **AI Assistant** tab, pick a provider, paste your
API key, click **Connect**, then choose a model from the list your key can use. The key is held only in memory
for your own session (never saved or logged) until you click **Forget key** or close the tab, and usage is
billed to your account with that provider. Everything else in the app works without a key.

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repo (with `app.py` and `requirements.txt` at the repo root).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch and `app.py`.
3. Under **Advanced settings**, choose Python 3.12. No secrets are needed: each person pastes their own
   AI key in the AI tab, so nobody can spend yours.
4. Deploy. The first build takes a few minutes (PyTorch is the big install).
5. Keep the **Light** preset there (about 1 GB of RAM); use **Robust** on a laptop.

## CSV format

One date column and one numeric column; optionally a series-id column and extra numeric columns:

```
Month,Passengers
1949-01,112
1949-02,118
```

The app guesses the columns; you can change them under **🧩 Columns** in the bar above the tabs. Duplicate dates are averaged and gaps are
interpolated (the app tells you when it does this).

## Sample data

All real data (see `data/SOURCES.md`): airline passengers, hospitality employees, US GDP, electricity & gas
production, US retail sales, daily bike sharing (with weather columns), and the bike-sharing file reshaped into
two series (casual vs registered riders) for many-series forecasting.
