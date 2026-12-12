"""
neuralforecast: deep learning models built on PyTorch. One global network is
trained on all series.

Horizon strategies (handout cheat sheet):
  one step     a network with h=1, cross_validation(step_size=1, refit=False)
  multi-step   LSTM / GRU / RNN(recurrent=True); every other network: an h=1
               model in a loop (predict a period, append it, predict again)
  multi-output a network with h=H: 1 network, H outputs

Network variability: each model can be trained with several random seeds;
the pipeline reports the median and the range across seeds.
"""

import logging

import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast import auto as nfa
from neuralforecast import models as nfm
from neuralforecast.losses.pytorch import MAE, MSE, DistributionLoss, MQLoss

from src.models.common import backtest_plan, future_h, wide_to_long
from src.models.params import C, F, I, ModelInfo, resolve
from src.settings import DATE_COL, ID_COL, PRESETS, RANDOM_SEED

for _name in ("pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric", "optuna"):
    logging.getLogger(_name).setLevel(logging.ERROR)

# Quiet, CPU-only training (Streamlit Cloud has no GPU).
TRAINER_KWARGS = dict(accelerator="cpu", enable_progress_bar=False, enable_model_summary=False,
                      logger=False, enable_checkpointing=False)

DOCS = "https://nixtlaverse.nixtla.io/neuralforecast/models.{}.html"
AUTO_DOCS = "https://nixtlaverse.nixtla.io/neuralforecast/models.html"
LOSSES = ["MAE", "MSE", "MQLoss (intervals)", "Normal (intervals)", "StudentT (intervals)"]
RECURRENT = {"LSTM", "GRU", "RNN"}

COMMON = (
    I("input_size", 0, 0, 2000, "Lookback window (Tx). 0 = 2 x horizon (one step: 2 x season)."),
    I("max_steps", 200, 10, 10000, "Training steps (scaled up by the Robust preset)."),
    F("learning_rate", 1e-3, 1e-5, 1.0, step=1e-4),
    I("batch_size", 32, 1, 1024, "Series per batch."),
    I("windows_batch_size", 256, 8, 4096, "Training windows per batch."),
    C("scaler_type", "standard", ["standard", "robust", "minmax", "minmax1", "invariant", "revin", "identity"],
      "How each input window is scaled before entering the network."),
    C("loss", "MAE", LOSSES, "Probabilistic losses also give model-based prediction intervals."),
    I("early_stop_patience_steps", -1, -1, 100, "-1 = off. Uses a validation split of one horizon."),
)
AUTO_COMMON = (
    I("num_samples", 0, 0, 200, "Hyperparameter configurations to try. 0 = preset default (Light 3, Robust 10)."),
    I("max_steps", 200, 10, 10000, "Training steps per trial."),
    C("loss", "MAE", LOSSES),
)


def _m(cls, desc, docs, extra=(), **kw):
    return ModelInfo(cls.__name__, "neuralforecast", desc, docs, COMMON + tuple(extra),
                     builder=cls, native_intervals=True, supports_exog=cls.EXOGENOUS_HIST, **kw)


def _auto(cls, desc):
    return ModelInfo(cls.__name__, "neuralforecast", desc, AUTO_DOCS, AUTO_COMMON, builder=cls,
                     native_intervals=True, is_auto=True)


CATALOG = {m.name: m for m in [
    _m(nfm.MLP, "Multilayer perceptron: the simplest network, fully connected layers.",
       DOCS.format("mlp"), (I("hidden_size", 128, 4, 4096), I("num_layers", 2, 1, 10))),
    _m(nfm.LSTM, "Long short-term memory recurrent network.", DOCS.format("lstm"),
       (I("encoder_hidden_size", 64, 4, 1024), I("encoder_n_layers", 2, 1, 6),
        F("encoder_dropout", 0.0, 0.0, 0.9, step=0.05), I("decoder_hidden_size", 64, 4, 1024),
        I("decoder_layers", 2, 1, 6))),
    _m(nfm.GRU, "Gated recurrent unit network (a lighter LSTM).", DOCS.format("gru"),
       (I("encoder_hidden_size", 64, 4, 1024), I("encoder_n_layers", 2, 1, 6),
        F("encoder_dropout", 0.0, 0.0, 0.9, step=0.05), I("decoder_hidden_size", 64, 4, 1024),
        I("decoder_layers", 2, 1, 6))),
    _m(nfm.RNN, "Elman recurrent network.", DOCS.format("rnn"),
       (I("encoder_hidden_size", 64, 4, 1024), I("encoder_n_layers", 2, 1, 6),
        I("decoder_hidden_size", 64, 4, 1024), I("decoder_layers", 2, 1, 6))),
    _m(nfm.TCN, "Temporal convolutional network (dilated causal convolutions).", DOCS.format("tcn"),
       (I("kernel_size", 2, 2, 10), I("encoder_hidden_size", 64, 4, 1024),
        I("decoder_hidden_size", 64, 4, 1024))),
    _m(nfm.NHITS, "Neural hierarchical interpolation: stacks of MLPs at several time scales.",
       DOCS.format("nhits"), (F("dropout_prob_theta", 0.0, 0.0, 0.9, step=0.05),
                              C("pooling_mode", "MaxPool1d", ["MaxPool1d", "AvgPool1d"]))),
    _m(nfm.NBEATS, "Neural basis expansion: interpretable trend and seasonality stacks.",
       DOCS.format("nbeats"), (F("dropout_prob_theta", 0.0, 0.0, 0.9, step=0.05),)),
    _m(nfm.DLinear, "Decomposition + linear layers: surprisingly strong and fast.",
       DOCS.format("dlinear"), (I("moving_avg_window", 25, 3, 501, "Odd number."),)),
    _m(nfm.NLinear, "Normalized linear model: one linear layer on the last-value-subtracted window.",
       DOCS.format("nlinear")),
    _m(nfm.TiDE, "Time-series dense encoder (MLP encoder-decoder).", DOCS.format("tide"),
       (I("hidden_size", 128, 4, 2048), I("num_encoder_layers", 1, 1, 6),
        I("num_decoder_layers", 1, 1, 6), F("dropout", 0.3, 0.0, 0.9, step=0.05))),
    _m(nfm.PatchTST, "Transformer on patches of the series.", DOCS.format("patchtst"),
       (I("patch_len", 16, 2, 128), I("stride", 8, 1, 128), I("encoder_layers", 3, 1, 8),
        I("n_heads", 16, 1, 32), I("hidden_size", 128, 8, 1024), F("dropout", 0.2, 0.0, 0.9, step=0.05))),
    _m(nfm.KAN, "Kolmogorov-Arnold network (learnable activation functions).", DOCS.format("kan"),
       (I("hidden_size", 512, 8, 4096), I("n_hidden_layers", 1, 1, 6), I("grid_size", 5, 2, 50))),
    _auto(nfa.AutoMLP, "MLP with automatic hyperparameter search (optuna)."),
    _auto(nfa.AutoLSTM, "LSTM with automatic hyperparameter search (optuna)."),
    _auto(nfa.AutoNHITS, "NHITS with automatic hyperparameter search (optuna)."),
    _auto(nfa.AutoDLinear, "DLinear with automatic hyperparameter search (optuna)."),
]}


def _loss(name: str, levels: list[int], want_intervals: bool):
    if not want_intervals or "intervals" not in name:
        return MSE() if name == "MSE" else MAE()
    if name.startswith("MQLoss"):
        return MQLoss(level=levels)
    return DistributionLoss(distribution=name.split()[0], level=levels)


def _steps(n: int, config: dict) -> int:
    return max(10, int(n * PRESETS[config["preset"]]["nn_steps_scale"]))


def _input_size(chosen: int, h: int, season: int) -> int:
    """The lookback window: the user's value, else 2 x horizon (2 x season for an h=1 network)."""
    return chosen or 2 * max(h if h > 1 else season, 2)


def _network_h(spec: dict, mode: str, horizon: int) -> int:
    """Output length of the network each strategy trains (multi-step non-recurrent = an h=1 net in a loop)."""
    if mode == "one_step":
        return 1
    if mode == "multi_step" and spec["model"] not in RECURRENT:
        return 1
    return horizon


def rows_needed(spec: dict, config: dict, mode: str) -> int:
    """
    Training periods a network needs before the first backtest cutoff: one full
    training window (input size + output length), plus the validation stretch
    when early stopping or an Auto search is on. Auto models use the smallest
    input size in their search space.
    """
    info = CATALOG[spec["model"]]
    p = resolve(info, spec["params"])
    h = _network_h(spec, mode, config["horizon"])
    if info.is_auto:
        multipliers = [m for m in info.builder.default_config.get("input_size_multiplier", [1]) if m > 0]
        inp = h * min(multipliers or [1])
    else:
        inp = _input_size(p["input_size"], h, config["season_length"])
    val = h if _needs_val([spec]) else 0
    return inp + h + val


def build(spec: dict, h: int, config: dict, ctx: dict, seed: int, recurrent: bool = False):
    """One network for one seed. Alias gets a '#s<seed>' suffix; the pipeline strips it."""
    info = CATALOG[spec["model"]]
    p = resolve(info, spec["params"])
    loss = _loss(p.pop("loss"), ctx["levels"], ctx["model_intervals"] and not ctx.get("no_native"))
    alias = f"{spec['alias']}#s{seed}"
    if info.is_auto:
        return _build_auto(info, p, h, config, loss, alias, seed)
    input_size = _input_size(p.pop("input_size"), h, ctx["season_length"])
    kwargs = dict(h=h, input_size=input_size, loss=loss, alias=alias, random_seed=seed,
                  **{k: v for k, v in p.items()}, **TRAINER_KWARGS)
    kwargs["max_steps"] = _steps(kwargs["max_steps"], config)
    if kwargs.get("early_stop_patience_steps", -1) > 0:
        kwargs["val_check_steps"] = max(10, kwargs["max_steps"] // 10)
    if info.name in RECURRENT:
        kwargs["recurrent"] = recurrent
    if ctx["exog_cols"] and info.supports_exog:
        kwargs["hist_exog_list"] = ctx["exog_cols"]
    return info.builder(**kwargs)


def _build_auto(info, p, h, config, loss, alias, seed):
    base = info.builder.get_default_config(h=h, backend="optuna")
    steps = _steps(p["max_steps"], config)

    def search_space(trial):
        cfg = base(trial)
        cfg.update(max_steps=steps, random_seed=seed, **TRAINER_KWARGS)
        return cfg

    samples = p["num_samples"] or PRESETS[config["preset"]]["auto_samples"]
    return info.builder(h=h, loss=loss, config=search_space, num_samples=samples, backend="optuna",
                        alias=alias)


def _seeds(config: dict) -> list[int]:
    return [RANDOM_SEED + i for i in range(max(1, config["n_seeds"]))]


def _long(wide: pd.DataFrame, models: list, ctx: dict) -> pd.DataFrame:
    """Long format with a `seed` column; `model` goes back to the user's alias."""
    out = wide_to_long(wide, [m.alias for m in models], ctx["levels"])
    split = out["model"].str.rsplit("#s", n=1, expand=True)
    out["model"], out["seed"] = split[0], split[1].astype(int)
    return out


def _data(df, ctx):
    return df[["unique_id", "ds", "y", *ctx["exog_cols"]]]


def _needs_val(specs):
    return any(CATALOG[s["model"]].is_auto or s["params"].get("early_stop_patience_steps", -1) > 0
               for s in specs)


def _cv(df, models, plan, specs, ctx):
    nf = NeuralForecast(models=models, freq=ctx["freq"], local_scaler_type=ctx["local_scaler"])
    val = plan["h"] if _needs_val(specs) else 0
    wide = nf.cross_validation(df=_data(df, ctx), n_windows=plan["n_windows"],
                               step_size=plan["step_size"], val_size=val, refit=False)
    return _long(wide, models, ctx)


def backtest(df: pd.DataFrame, specs: list[dict], config: dict, mode: str, ctx: dict) -> pd.DataFrame:
    plan = backtest_plan(mode, config)
    seeds = _seeds(config)
    if mode in ("one_step", "multi_output"):
        models = [build(s, plan["h"], config, ctx, seed) for s in specs for seed in seeds]
        return _cv(df, models, plan, specs, ctx)

    # multi-step: recurrent networks natively, everything else in a loop
    rec = [s for s in specs if s["model"] in RECURRENT]
    loop = [s for s in specs if s["model"] not in RECURRENT]
    frames = []
    if rec:
        models = [build(s, plan["h"], config, ctx, seed, recurrent=True) for s in rec for seed in seeds]
        frames.append(_cv(df, models, plan, rec, ctx))
    if loop:
        frames.append(_loop_backtest(df, loop, plan, config, ctx, seeds))
    return pd.concat(frames, ignore_index=True)


def forecast(df: pd.DataFrame, specs: list[dict], config: dict, mode: str, ctx: dict) -> pd.DataFrame:
    h = future_h(mode, config)
    seeds = _seeds(config)
    if mode == "multi_step":
        rec = [s for s in specs if s["model"] in RECURRENT]
        loop = [s for s in specs if s["model"] not in RECURRENT]
    else:
        rec, loop = specs, []
    frames = []
    if rec:
        models = [build(s, h, config, ctx, seed, recurrent=mode == "multi_step") for s in rec for seed in seeds]
        nf = NeuralForecast(models=models, freq=ctx["freq"], local_scaler_type=ctx["local_scaler"])
        nf.fit(df=_data(df, ctx), val_size=h if _needs_val(rec) else 0)
        frames.append(_long(nf.predict(), models, ctx))
    if loop:
        engines = _fit_one_step(df, loop, config, ctx, seeds)
        frames.append(_roll(engines, _data(df, ctx), h, ctx, ctx.get("x_future")))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# The "MLP: a loop" strategy: an h=1 network predicts one period at a time,
# and each prediction is appended to the history before the next one.
# ---------------------------------------------------------------------------
def _fit_one_step(train: pd.DataFrame, specs, config, ctx, seeds) -> list[NeuralForecast]:
    """One small engine per model/seed, so each can follow its own forecast path."""
    loop_ctx = {**ctx, "no_native": True}  # 1-step intervals would be too narrow for h steps
    engines = []
    for spec in specs:
        for seed in seeds:
            nf = NeuralForecast(models=[build(spec, 1, config, loop_ctx, seed)], freq=ctx["freq"],
                                local_scaler_type=ctx["local_scaler"])
            nf.fit(df=_data(train, ctx), val_size=1 if _needs_val([spec]) else 0)
            engines.append(nf)
    return engines


def _roll(engines, history: pd.DataFrame, h: int, ctx: dict, exog_source: pd.DataFrame | None):
    """Predict h steps recursively with every engine. Returns long format."""
    rows = []
    for nf in engines:
        alias = nf.models[0].alias
        path = history.copy()
        for _ in range(h):
            pred = nf.predict(df=path)[[ID_COL, DATE_COL, alias]]
            rows.append(pred.rename(columns={alias: "yhat"}).assign(model=alias))
            new = pred.rename(columns={alias: "y"})
            if ctx["exog_cols"]:
                new = new.merge(exog_source[[ID_COL, DATE_COL, *ctx["exog_cols"]]],
                                on=[ID_COL, DATE_COL], how="left")
            path = pd.concat([path, new], ignore_index=True)
    out = pd.concat(rows, ignore_index=True)
    split = out["model"].str.rsplit("#s", n=1, expand=True)
    out["model"], out["seed"] = split[0], split[1].astype(int)
    for lv in ctx["levels"]:
        out[f"lo_{lv}"] = np.nan
        out[f"hi_{lv}"] = np.nan
    out[ID_COL] = out[ID_COL].astype(str)
    return out


def _loop_backtest(df, specs, plan, config, ctx, seeds):
    """Train once before the first cutoff (refit=False), then roll forward from each cutoff."""
    h, w, step = plan["h"], plan["n_windows"], plan["step_size"]
    data = _data(df, ctx)
    n = data.groupby(ID_COL).cumcount(ascending=False)  # 0 = last row of each series
    first_cutoff = (w - 1) * step + h                    # rows held out after the first cutoff
    engines = _fit_one_step(df[n >= first_cutoff], specs, config, ctx, seeds)
    frames = []
    for i in range(w):
        back = (w - 1 - i) * step + h                    # rows after this cutoff
        history = data[n >= back]
        cutoffs = history.groupby(ID_COL)[DATE_COL].max().rename("cutoff")
        fc = _roll(engines, history, h, ctx, data)
        fc = fc.merge(cutoffs, left_on=ID_COL, right_index=True)
        frames.append(fc)
    out = pd.concat(frames, ignore_index=True)
    actual = data[[ID_COL, DATE_COL, "y"]].assign(**{ID_COL: data[ID_COL].astype(str)})
    return out.merge(actual, on=[ID_COL, DATE_COL], how="inner")
