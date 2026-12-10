"""
Static (matplotlib) versions of the key charts, for the printable report.
Plotly charts need a headless browser to export as images, which Streamlit
Cloud doesn't have; matplotlib works everywhere.
"""

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.settings import DATE_COL, ID_COL, MODES, TARGET_COL  # noqa: E402

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _style(ax, title):
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))


def forecast_png(df, fc, model, mode, uid, levels, history_points=120) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    hist = df[df[ID_COL] == uid].tail(history_points)
    ax.plot(hist[DATE_COL], hist[TARGET_COL], color="#2b2b2b", lw=1.3, label="Actual")
    part = fc[(fc[ID_COL] == uid) & (fc["model"] == model) & (fc["mode"] == mode)].sort_values(DATE_COL)
    for i, lv in enumerate(sorted(levels, reverse=True)):
        if f"lo_{lv}" in part and part[f"lo_{lv}"].notna().any():
            ax.fill_between(part[DATE_COL], part[f"lo_{lv}"], part[f"hi_{lv}"], color=COLORS[0],
                            alpha=0.15 + 0.1 * i, lw=0, label=f"Model {lv}% interval")
        if f"conf_lo_{lv}" in part and part[f"conf_lo_{lv}"].notna().any():
            style = "--" if i == 0 else "-."
            ax.plot(part[DATE_COL], part[f"conf_lo_{lv}"], style, color=COLORS[1], lw=1, label=f"Conformal {lv}%")
            ax.plot(part[DATE_COL], part[f"conf_hi_{lv}"], style, color=COLORS[1], lw=1)
    ax.plot(part[DATE_COL], part["yhat"], color=COLORS[0], lw=2, marker="o", ms=2.5, label=model)
    _style(ax, f"Forecast: {model} ({MODES[mode]}), {uid}")
    ax.legend(fontsize=7, ncols=3, frameon=False, loc="upper left")
    return _png(fig)


def backtest_png(df, cv, model, mode, uid) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    part = cv[(cv["model"] == model) & (cv["mode"] == mode) & (cv[ID_COL] == uid)]
    hist = df[df[ID_COL] == uid]
    if not part.empty:
        span = part[DATE_COL].max() - part[DATE_COL].min()
        hist = hist[hist[DATE_COL] >= part[DATE_COL].min() - 2 * span]
    ax.plot(hist[DATE_COL], hist[TARGET_COL], color="#2b2b2b", lw=1.3, label="Actual")
    groups = [(None, part)] if mode == "one_step" else list(part.groupby("cutoff"))
    for j, (cutoff, w) in enumerate(groups):
        w = w.sort_values(DATE_COL)
        ax.plot(w[DATE_COL], w["yhat"], color=COLORS[0], lw=1.8, label="Backtest forecast" if j == 0 else None)
        if cutoff is not None:
            ax.axvline(cutoff, color="gray", lw=0.8, ls=":")
    _style(ax, f"Backtest: {model} ({MODES[mode]}), {uid}")
    ax.legend(fontsize=7, frameon=False)
    return _png(fig)


def spread_png(per_fold: pd.DataFrame, metric: str, labels: list[tuple[str, str]]) -> bytes:
    data, names = [], []
    for model, mode in labels:
        vals = per_fold[(per_fold["model"] == model) & (per_fold["mode"] == mode)][metric].dropna()
        if len(vals):
            data.append(vals.to_numpy())
            names.append(f"{model}\n{MODES[mode].split(' ')[0]}")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    if data:
        ax.boxplot(data, tick_labels=names, showmeans=True)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} across backtest folds", fontsize=11, loc="left")
    ax.grid(alpha=0.25, axis="y")
    ax.tick_params(axis="x", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def history_png(df: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, (uid, part) in enumerate(df.groupby(ID_COL)):
        ax.plot(part[DATE_COL], part[TARGET_COL], lw=1.2, color=COLORS[i % len(COLORS)], label=str(uid))
    _style(ax, "Time series")
    if df[ID_COL].nunique() > 1:
        ax.legend(fontsize=7, frameon=False)
    return _png(fig)
