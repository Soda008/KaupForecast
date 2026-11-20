# Nixtla Forecasting App

A Streamlit app that compares forecasting models from all three Nixtla libraries
(**statsforecast**, **mlforecast**, **neuralforecast**) on any single time series,
using rolling-window backtests to rank them.

**Live app:** _add your Streamlit Cloud link here_

## Features

- Load a bundled real dataset or upload your own CSV (any date column + numeric column)
- Automatic frequency detection (hourly → yearly), with manual override; data is resampled to the chosen frequency
- Configurable forecast horizon, season length and number of backtest windows
- 7 models across 3 libraries:
  | Library | Models |
  |---|---|
  | statsforecast | AutoARIMA, AutoETS, SeasonalNaive |
  | mlforecast | LightGBM, RandomForest |
  | neuralforecast | LSTM, MLP |
- Rolling cross-validation with each library's built-in `cross_validation`
- Metrics: RMSE, MAE, MAPE, sMAPE, averaged over windows, with a ranked leaderboard
- Plots: actual vs backtest forecast for each model, top-3 comparison, future forecast
- Save / reload model settings as a JSON config file
- Clear error messages for bad files, non-time-series data, too-short series, bad settings

## Architecture

```
Final_Project/
├── app.py                  # Streamlit entry point: wires UI → pipeline → results
├── requirements.txt
├── configs/
│   └── example_config.json # sample saved configuration
├── data/                   # real sample datasets (CSV)
├── src/                    # all logic, no Streamlit code
│   ├── settings.py         # constants: frequencies, model lists, defaults, datasets
│   ├── data_loader.py      # read CSV, guess date/value columns, DataError
│   ├── preprocessing.py    # clean → Nixtla format, frequency detection/resampling, length checks
│   ├── features.py         # mlforecast features: lags, calendar features, differencing
│   ├── models/
│   │   ├── stats_models.py   # statsforecast
│   │   ├── ml_models.py      # mlforecast
│   │   └── neural_models.py  # neuralforecast
│   ├── pipeline.py         # runs every library, merges results, isolates failures
│   ├── evaluation.py       # metrics + leaderboard
│   ├── plots.py            # Plotly figures
│   └── config_io.py        # save/load JSON configs with validation
└── ui/
    ├── sidebar.py          # dataset + model configuration widgets
    └── results.py          # data overview, leaderboard, plots, downloads
```

Data flow:

```
CSV ─► data_loader ─► preprocessing ─► pipeline.run_backtest ─► evaluation ─► ui/results
                       (unique_id,ds,y)  pipeline.run_forecast ─────────────►
```

Separation of concerns:
- **Preprocessing** (`preprocessing.py`, `features.py`) only prepares data.
- **Model training** lives in `src/models/`, one file per library. Each file exposes the same three functions,
  `build_models(config)`, `backtest(df, config)` and `forecast(df, config)`, so if one library breaks you know exactly
  which file to open.
- **Forecast generation** (`pipeline.run_forecast`) refits on the full history and predicts the next `horizon` periods.
- **UI** (`ui/`, `app.py`) only displays things; `src/` has no Streamlit imports.

## How the Nixtla packages fit together

All three libraries share the same data format, a long dataframe with columns `unique_id`, `ds`, `y`,
and the same `cross_validation(h, n_windows, step_size)` idea. That is what makes a fair comparison possible:

| | statsforecast | mlforecast | neuralforecast |
|---|---|---|---|
| Approach | One statistical model fitted per series | Gradient boosting / trees on engineered features | Neural networks trained on windows of the series |
| Features | None needed (models handle trend/seasonality) | Lags, calendar features, differenced target (`features.py`) | Raw lookback window (`input_size`) |
| Multi-step | Model-native | Recursive (predictions become lags) | Direct (outputs all `h` steps at once) |
| Backtest refit | Refit every window | Refit every window | Trained once, then predicts every window (fast) |

Backtesting uses `n_windows` non-overlapping windows (`step_size = horizon`). Each library returns
`unique_id, ds, cutoff, y, <model columns>`; `pipeline.py` joins them on `(unique_id, ds, cutoff)`, so
every model is scored on exactly the same points. If one library throws an error, the others still run and
the app shows a warning.

## Run locally

Python 3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repo (with `app.py` and `requirements.txt` at the repo root).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch and `app.py`.
3. Under **Advanced settings**, choose Python 3.12.
4. Deploy. The first build takes a few minutes (PyTorch is the big install).

## CSV format

Any CSV with one date column and one numeric column works, e.g.:

```
Month,Passengers
1949-01,112
1949-02,118
```

The app guesses the columns; you can change them in the sidebar. Duplicate dates are averaged and gaps are
interpolated (the app tells you when it does this).

## Sample data

Bundled datasets (all real, copied from the course repository's `data/` folder):
- `airline_passengers.csv`: Box & Jenkins monthly international airline passengers, 1949–1960
- `HospitalityEmployees.csv`: monthly leisure & hospitality employees (thousands), 1990–2018
- `US_gdp.csv`: U.S. nominal GDP, quarterly (FRED series `GDP`)
