"""
Plotly figures. Each function takes dataframes and returns a figure; no
Streamlit code here, so plots can be reused or tested on their own.

Interval overlays: model-based intervals are drawn as filled bands,
conformal intervals as dashed boundary lines, and the seed range of a neural
network as a dotted band, so all three can be shown on the same chart.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots

from src.settings import DATE_COL, ID_COL, MODES, TARGET_COL

ACTUAL_COLOR = "#2b2b2b"
PALETTE = qualitative.Plotly


def color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _layout(fig: go.Figure, title: str, height: int = 440, y_title: str = "Value") -> go.Figure:
    fig.update_layout(title=title, template="plotly_white", hovermode="x unified", height=height,
                      xaxis_title="Date", yaxis_title=y_title, margin=dict(t=60, b=40),
                      legend=dict(orientation="h", y=-0.18))
    return fig


def _actual(df: pd.DataFrame, name: str = "Actual") -> go.Scatter:
    return go.Scatter(x=df[DATE_COL], y=df[TARGET_COL], name=name, mode="lines",
                      line=dict(color=ACTUAL_COLOR, width=1.6))


def _band(fig, x, lo, hi, name, clr, alpha, group, dash=None, show=True):
    """Filled band (dash=None) or dashed boundary lines (dash='dash')."""
    if dash is None:
        fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), showlegend=False,
                                 legendgroup=group, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=_rgba(clr, alpha), name=name, legendgroup=group, showlegend=show))
    else:
        for i, (series, label) in enumerate(((lo, "lo"), (hi, "hi"))):
            fig.add_trace(go.Scatter(x=x, y=series, mode="lines", name=name, legendgroup=group,
                                     showlegend=show and i == 0, line=dict(color=clr, width=1.2, dash=dash),
                                     hovertemplate=f"{name} {label}: %{{y:,.2f}}<extra></extra>"))


def _add_intervals(fig, part, clr, label, bands, levels, show_seeds, show=True):
    x = part[DATE_COL]
    for lv_i, lv in enumerate(sorted(levels, reverse=True)):
        if "model" in bands and f"lo_{lv}" in part and part[f"lo_{lv}"].notna().any():
            _band(fig, x, part[f"lo_{lv}"], part[f"hi_{lv}"], f"{label} model {lv}%", clr,
                  0.12 + 0.1 * lv_i, f"{label}-model-{lv}", show=show)
        if "conformal" in bands and f"conf_lo_{lv}" in part and part[f"conf_lo_{lv}"].notna().any():
            _band(fig, x, part[f"conf_lo_{lv}"], part[f"conf_hi_{lv}"], f"{label} conformal {lv}%", clr,
                  0, f"{label}-conf-{lv}", dash="dash" if lv_i == 0 else "dashdot", show=show)
    if show_seeds and "seed_lo" in part and part["seed_lo"].notna().any():
        _band(fig, x, part["seed_lo"], part["seed_hi"], f"{label} seed range", clr, 0, f"{label}-seed",
              dash="dot", show=show)


def history_figure(df: pd.DataFrame, title: str = "Time series") -> go.Figure:
    fig = go.Figure()
    for i, (uid, part) in enumerate(df.groupby(ID_COL)):
        fig.add_trace(go.Scatter(x=part[DATE_COL], y=part[TARGET_COL], name=str(uid), mode="lines",
                                 line=dict(color=ACTUAL_COLOR if df[ID_COL].nunique() == 1 else color(i), width=1.6)))
    return _layout(fig, title)


def forecast_figure(df, fc, models, mode, uid, bands=("model", "conformal"), levels=(80, 95),
                    show_seeds=True, history_points: int | None = None) -> go.Figure:
    """History followed by each selected model's future forecast, with interval overlays."""
    hist = df[df[ID_COL] == uid]
    if history_points:
        hist = hist.tail(history_points)
    fig = go.Figure(_actual(hist))
    sel = fc[(fc[ID_COL] == uid) & (fc["mode"] == mode)]
    for i, model in enumerate(models):
        part = sel[sel["model"] == model].sort_values(DATE_COL)
        if part.empty:
            continue
        clr = color(i)
        _add_intervals(fig, part, clr, model, bands, levels, show_seeds)
        fig.add_trace(go.Scatter(x=part[DATE_COL], y=part["yhat"], mode="lines+markers", name=model,
                                 line=dict(color=clr, width=2.4), marker=dict(size=4)))
    return _layout(fig, f"Future forecast ({MODES.get(mode, mode)}), {uid}")


def backtest_figure(df, cv, model, mode, uid, bands=("conformal",), levels=(80, 95), clr=None,
                    show_seeds=True) -> go.Figure:
    """Actual vs one model's backtest forecasts; dotted lines mark each window's cutoff."""
    clr = clr or color(0)
    part = cv[(cv["model"] == model) & (cv["mode"] == mode) & (cv[ID_COL] == uid)]
    hist = df[df[ID_COL] == uid]
    if not part.empty:
        span = part[DATE_COL].max() - part[DATE_COL].min()
        hist = hist[hist[DATE_COL] >= part[DATE_COL].min() - 2 * span]
    fig = go.Figure(_actual(hist))
    # one-step windows are single points: draw them as one line
    windows = [(None, part)] if mode == "one_step" else list(part.groupby("cutoff"))
    for j, (cutoff, w) in enumerate(windows):
        w = w.sort_values(DATE_COL)
        _add_intervals(fig, w, clr, model, bands, levels, show_seeds, show=j == 0)
        fig.add_trace(go.Scatter(x=w[DATE_COL], y=w["yhat"], mode="lines+markers", name=f"{model} backtest",
                                 legendgroup=model, showlegend=j == 0, line=dict(color=clr, width=2),
                                 marker=dict(size=4)))
        if cutoff is not None:
            fig.add_vline(x=cutoff, line=dict(color="gray", width=1, dash="dot"))
    return _layout(fig, f"{model}, {MODES.get(mode, mode)}: actual vs backtest", height=400)


def comparison_figure(df, cv, models, mode, uid) -> go.Figure:
    """Top models' backtest forecasts on one chart."""
    hist = df[df[ID_COL] == uid]
    sel = cv[(cv[ID_COL] == uid) & (cv["mode"] == mode)]
    if not sel.empty:
        span = sel[DATE_COL].max() - sel[DATE_COL].min()
        hist = hist[hist[DATE_COL] >= sel[DATE_COL].min() - 2 * span]
    fig = go.Figure(_actual(hist))
    for i, model in enumerate(models):
        part = sel[sel["model"] == model]
        groups = [(None, part)] if mode == "one_step" else list(part.groupby("cutoff"))
        for j, (_, w) in enumerate(groups):
            w = w.sort_values(DATE_COL)
            fig.add_trace(go.Scatter(x=w[DATE_COL], y=w["yhat"], mode="lines", name=model, legendgroup=model,
                                     showlegend=j == 0, line=dict(color=color(i), width=2)))
    return _layout(fig, f"Top models compared ({MODES.get(mode, mode)}), {uid}")


def error_spread_figure(per_fold: pd.DataFrame, metric: str, order: list[str]) -> go.Figure:
    """Box plot of the metric across backtest folds: a spread, not one lucky number."""
    fig = go.Figure()
    per_fold = per_fold.assign(label=per_fold["model"] + " | " + per_fold["mode"].map(MODES).str.split(" ").str[0])
    labels = [label for label in order if label in set(per_fold["label"])]
    for i, label in enumerate(labels):
        vals = per_fold.loc[per_fold["label"] == label, metric]
        fig.add_trace(go.Box(y=vals, name=label, boxpoints="all", jitter=0.3, marker_color=color(i), showlegend=False))
    fig.update_layout(template="plotly_white", height=420, yaxis_title=metric,
                      title=f"{metric} across backtest folds (each dot = one window)", margin=dict(t=60, b=120))
    return fig


def coverage_figure(coverage: pd.DataFrame, levels: list[int]) -> go.Figure:
    """Actual coverage vs the promised level for each model and interval type."""
    fig = go.Figure()
    labels = coverage["model"] + " | " + coverage["mode"].map(MODES).str.split(" ").str[0]
    i = 0
    for kind in ("model", "conformal"):
        for lv in levels:
            col = f"{kind} {lv}% coverage"
            if col in coverage and coverage[col].notna().any():
                fig.add_trace(go.Bar(x=labels, y=coverage[col], name=f"{kind} {lv}%", marker_color=color(i)))
                i += 1
    for lv in levels:
        fig.add_hline(y=lv, line=dict(color="gray", dash="dot"), annotation_text=f"target {lv}%")
    fig.update_layout(template="plotly_white", barmode="group", height=420, yaxis_title="Coverage (%)",
                      title="How often the actual value fell inside the interval", margin=dict(t=60, b=120))
    return fig


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def stl_figure(decomp: pd.DataFrame, ds: pd.Series) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=["Observed", "Trend", "Seasonal", "Remainder"])
    for r, col in enumerate(["observed", "trend", "seasonal", "remainder"], start=1):
        fig.add_trace(go.Scatter(x=ds, y=decomp[col], mode="lines", line=dict(color=color(r - 1)),
                                 showlegend=False), row=r, col=1)
    fig.update_layout(template="plotly_white", height=620, title="STL decomposition", margin=dict(t=70))
    return fig


def seasonal_figure(part: pd.DataFrame, season: int, freq_label: str) -> go.Figure:
    """One line per seasonal cycle (e.g. per year for monthly data)."""
    part = part.reset_index(drop=True)
    pos = np.arange(len(part))
    labels = {"Monthly": "Month", "Quarterly": "Quarter", "Daily": "Day of week", "Hourly": "Hour",
              "Weekly": "Week"}
    fig = go.Figure()
    cycles = pos // season
    n = cycles.max() + 1
    for c in range(n):
        m = cycles == c
        shade = 0.25 + 0.75 * c / max(n - 1, 1)
        fig.add_trace(go.Scatter(x=pos[m] % season + 1, y=part.loc[m, TARGET_COL], mode="lines",
                                 name=str(part.loc[m, DATE_COL].iloc[0].date()),
                                 line=dict(color=f"rgba(31,119,180,{shade:.2f})", width=1.2),
                                 showlegend=bool(n <= 15)))
    fig.update_layout(template="plotly_white", height=420, xaxis_title=f"{labels.get(freq_label, 'Position')} in cycle",
                      yaxis_title="Value", title=f"Seasonal plot (one line per {season}-period cycle)")
    return fig


def acf_figure(table: pd.DataFrame, column: str, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=table["lag"], y=table[column], marker_color=color(0), name=column.upper()))
    b = table["bound"].iloc[0]
    for y in (b, -b):
        fig.add_hline(y=y, line=dict(color="red", dash="dash", width=1))
    fig.update_layout(template="plotly_white", height=300, title=title, xaxis_title="Lag",
                      yaxis_title=column.upper(), margin=dict(t=50))
    return fig


def transform_figure(before: pd.DataFrame, after: pd.DataFrame, uid: str) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Original", "After transforms"])
    b, a = before[before[ID_COL] == uid], after[after[ID_COL] == uid]
    fig.add_trace(go.Scatter(x=b[DATE_COL], y=b[TARGET_COL], line=dict(color=ACTUAL_COLOR), showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=a[DATE_COL], y=a[TARGET_COL], line=dict(color=color(1)), showlegend=False), 1, 2)
    fig.update_layout(template="plotly_white", height=340, title="Series before and after the transforms",
                      margin=dict(t=70))
    return fig


def residual_figures(res: pd.DataFrame, acf_table: pd.DataFrame | None) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Residuals over time", "Distribution", "ACF of residuals"],
                        column_widths=[0.45, 0.25, 0.3])
    fig.add_trace(go.Scatter(x=res["ds"], y=res["residual"], mode="lines+markers", marker=dict(size=4),
                             line=dict(color=color(0)), showlegend=False), 1, 1)
    fig.add_hline(y=0, line=dict(color="gray", dash="dot"), row=1, col=1)
    fig.add_trace(go.Histogram(x=res["residual"], marker_color=color(0), showlegend=False, nbinsx=25), 1, 2)
    if acf_table is not None:
        fig.add_trace(go.Bar(x=acf_table["lag"][1:], y=acf_table["acf"][1:], marker_color=color(0), showlegend=False), 1, 3)
        b = acf_table["bound"].iloc[0]
        for y in (b, -b):
            fig.add_hline(y=y, line=dict(color="red", dash="dash", width=1), row=1, col=3)
    fig.update_layout(template="plotly_white", height=340, margin=dict(t=50))
    return fig
