"""
Plotly figures. Each function takes dataframes and returns a figure; no
Streamlit code here, so plots can be reused or tested on their own.

Look: black background, the actual series in KaupTrader neon green.
Colorblind mode swaps to the Okabe-Ito palette (safe for the common kinds of
color blindness), draws the actual series in white and gives each model its
own line dash, so nothing depends on color alone.

Interval overlays are soft shaded bands, never lines: model-based intervals
in a soft tint of the model's color, conformal intervals in a paler, washed-out
tint of it (so both can be shown at once), and the seed range of a neural
network as a faint dotted outline.
"""

from contextvars import ContextVar

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.settings import DATE_COL, ID_COL, MODES, TARGET_COL

NEON = "#39FF14"
BG = "#000000"
GRID = "#1f1f1f"
TEXT = NEON  # chart titles, axes and legends match the app text

STANDARD = {"actual": NEON, "ref": "#888888", "alarm": "#FF3131",
            "palette": ["#FF5F1F", "#00E5FF", "#FF3FD8", "#FFD300", "#B388FF", "#FF8A80", "#7CFFCB", "#C0C0C0"]}
# Okabe & Ito (2008): distinguishable with protanopia, deuteranopia and tritanopia
COLORBLIND = {"actual": "#FFFFFF", "ref": "#999999", "alarm": "#E69F00",
              "palette": ["#E69F00", "#56B4E9", "#F0E442", "#CC79A7", "#0072B2", "#D55E00", "#009E73", "#BBBBBB"]}
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]

_colorblind: ContextVar[bool] = ContextVar("colorblind", default=False)


def set_colorblind(on: bool) -> None:
    """Called once per page run. A ContextVar keeps each visitor's choice separate."""
    _colorblind.set(bool(on))


def _theme() -> dict:
    return COLORBLIND if _colorblind.get() else STANDARD


def actual_color() -> str:
    return _theme()["actual"]


def color(i: int) -> str:
    pal = _theme()["palette"]
    return pal[i % len(pal)]


def dash(i: int) -> str:
    """Line dash for model i: varied only in colorblind mode."""
    return DASHES[i % len(DASHES)] if _colorblind.get() else "solid"


def _soft(hex_color: str, wash: float) -> str:
    """Blend a color toward light gray: a softer, pastel version of it."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    r, g, b = (round(c + (220 - c) * wash) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style(fig: go.Figure, height: int | None = None, title: str | None = None) -> go.Figure:
    """Black background, dim grid, drag-a-box-to-zoom (double-click resets)."""
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TEXT),
                      dragmode="zoom", hoverlabel=dict(bgcolor="#111111", bordercolor=NEON if not _colorblind.get()
                                                       else "#FFFFFF"))
    if height:
        fig.update_layout(height=height)
    if title:
        fig.update_layout(title=title)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#333333")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#333333")
    return fig


def _layout(fig: go.Figure, title: str, height: int = 440, y_title: str = "Value") -> go.Figure:
    fig.update_layout(hovermode="x unified", xaxis_title="Date", yaxis_title=y_title, margin=dict(t=60, b=40),
                      legend=dict(orientation="h", y=-0.18))
    return style(fig, height, title)


def _actual(df: pd.DataFrame, name: str = "Actual") -> go.Scatter:
    return go.Scatter(x=df[DATE_COL], y=df[TARGET_COL], name=name, mode="lines",
                      line=dict(color=actual_color(), width=1.8))


def _band(fig, x, lo, hi, name, fill, group, show=True, outline=None):
    """A soft shaded band between lo and hi; hovering shows the range."""
    edge = dict(width=1, color=outline, dash="dot") if outline else dict(width=0)
    fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=edge, showlegend=False,
                             legendgroup=group, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=edge, fill="tonexty", fillcolor=fill,
                             name=name, legendgroup=group, showlegend=show, customdata=np.asarray(hi),
                             hovertemplate=f"{name}: %{{y:,.2f}} to %{{customdata:,.2f}}<extra></extra>"))


def _add_intervals(fig, part, clr, label, bands, levels, show_seeds, show=True):
    """Outer (wider) levels are drawn first and fainter, so the inner band reads as the core."""
    x = part[DATE_COL]
    for lv_i, lv in enumerate(sorted(levels, reverse=True)):
        if "model" in bands and f"lo_{lv}" in part and part[f"lo_{lv}"].notna().any():
            _band(fig, x, part[f"lo_{lv}"], part[f"hi_{lv}"], f"{label} model {lv}%",
                  _rgba(clr, 0.16 + 0.1 * lv_i), f"{label}-model-{lv}", show=show)
        if "conformal" in bands and f"conf_lo_{lv}" in part and part[f"conf_lo_{lv}"].notna().any():
            _band(fig, x, part[f"conf_lo_{lv}"], part[f"conf_hi_{lv}"], f"{label} conformal {lv}%",
                  _rgba(_soft(clr, 0.55), 0.12 + 0.08 * lv_i), f"{label}-conf-{lv}", show=show)
    if show_seeds and "seed_lo" in part and part["seed_lo"].notna().any():
        _band(fig, x, part["seed_lo"], part["seed_hi"], f"{label} seed range", _rgba(clr, 0.06),
              f"{label}-seed", show=show, outline=_rgba(clr, 0.6))


def sparkline(dates: pd.Series, values: pd.Series) -> go.Figure:
    """A tiny axis-free line of the whole series, for the start-screen cards."""
    fig = go.Figure(go.Scatter(x=dates, y=values, mode="lines", line=dict(color=actual_color(), width=1.5),
                               hoverinfo="skip"))
    fig.update_layout(height=90, margin=dict(l=0, r=0, t=4, b=4), showlegend=False)
    style(fig)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def history_figure(df: pd.DataFrame, title: str = "Time series") -> go.Figure:
    fig = go.Figure()
    for i, (uid, part) in enumerate(df.groupby(ID_COL)):
        fig.add_trace(go.Scatter(x=part[DATE_COL], y=part[TARGET_COL], name=str(uid), mode="lines",
                                 line=dict(color=actual_color() if df[ID_COL].nunique() == 1 else color(i), width=1.6,
                                           dash="solid" if df[ID_COL].nunique() == 1 else dash(i))))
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
                                 line=dict(color=clr, width=2.4, dash=dash(i)), marker=dict(size=4)))
    return _layout(fig, f"Future forecast ({MODES.get(mode, mode)}), {uid}")


def backtest_figure(df, cv, model, mode, uid, bands=("conformal",), levels=(80, 95), clr=None,
                    show_seeds=True, line_dash: str = "solid") -> go.Figure:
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
                                 legendgroup=model, showlegend=j == 0,
                                 line=dict(color=clr, width=2, dash=line_dash), marker=dict(size=4)))
        if cutoff is not None:
            fig.add_vline(x=cutoff, line=dict(color=_theme()["ref"], width=1, dash="dot"))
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
                                     showlegend=j == 0, line=dict(color=color(i), width=2, dash=dash(i))))
    return _layout(fig, f"Top models compared ({MODES.get(mode, mode)}), {uid}")


def error_spread_figure(per_fold: pd.DataFrame, metric: str, order: list[str]) -> go.Figure:
    """Box plot of the metric across backtest folds: a spread, not one lucky number."""
    fig = go.Figure()
    per_fold = per_fold.assign(label=per_fold["model"] + " | " + per_fold["mode"].map(MODES).str.split(" ").str[0])
    labels = [label for label in order if label in set(per_fold["label"])]
    for i, label in enumerate(labels):
        vals = per_fold.loc[per_fold["label"] == label, metric]
        fig.add_trace(go.Box(y=vals, name=label, boxpoints="all", jitter=0.3, marker_color=color(i), showlegend=False))
    fig.update_layout(yaxis_title=metric, margin=dict(t=60, b=120))
    return style(fig, 420, f"{metric} across backtest folds (each dot = one window)")


def coverage_figure(coverage: pd.DataFrame, levels: list[int]) -> go.Figure:
    """Actual coverage vs the promised level for each model and interval type."""
    fig = go.Figure()
    labels = coverage["model"] + " | " + coverage["mode"].map(MODES).str.split(" ").str[0]
    i = 0
    for kind in ("model", "conformal"):
        for lv in levels:
            col = f"{kind} {lv}% coverage"
            if col in coverage and coverage[col].notna().any():
                fig.add_trace(go.Bar(x=labels, y=coverage[col], name=f"{kind} {lv}%", marker_color=color(i),
                                     marker_pattern_shape=["", "/", ".", "x", "-", "+"][i % 6]
                                     if _colorblind.get() else ""))
                i += 1
    for lv in levels:
        fig.add_hline(y=lv, line=dict(color=_theme()["ref"], dash="dot"), annotation_text=f"target {lv}%")
    fig.update_layout(barmode="group", yaxis_title="Coverage (%)", margin=dict(t=60, b=120))
    return style(fig, 420, "How often the actual value fell inside the interval")


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def stl_figure(decomp: pd.DataFrame, ds: pd.Series) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=["Observed", "Trend", "Seasonal", "Remainder"])
    for r, col in enumerate(["observed", "trend", "seasonal", "remainder"], start=1):
        fig.add_trace(go.Scatter(x=ds, y=decomp[col], mode="lines",
                                 line=dict(color=actual_color() if r == 1 else color(r - 2)),
                                 showlegend=False), row=r, col=1)
    fig.update_layout(margin=dict(t=70))
    return style(fig, 620, "STL decomposition")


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
                                 line=dict(color=_rgba(actual_color(), shade), width=1.2),
                                 showlegend=bool(n <= 15)))
    fig.update_layout(xaxis_title=f"{labels.get(freq_label, 'Position')} in cycle", yaxis_title="Value")
    return style(fig, 420, f"Seasonal plot (one line per {season}-period cycle)")


def acf_figure(table: pd.DataFrame, column: str, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=table["lag"], y=table[column], marker_color=actual_color(), name=column.upper()))
    b = table["bound"].iloc[0]
    for y in (b, -b):
        fig.add_hline(y=y, line=dict(color=_theme()["alarm"], dash="dash", width=1))
    fig.update_layout(xaxis_title="Lag", yaxis_title=column.upper(), margin=dict(t=50))
    return style(fig, 300, title)


def transform_figure(before: pd.DataFrame, after: pd.DataFrame, uid: str) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Original", "After transforms"])
    b, a = before[before[ID_COL] == uid], after[after[ID_COL] == uid]
    fig.add_trace(go.Scatter(x=b[DATE_COL], y=b[TARGET_COL], line=dict(color=actual_color()), showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=a[DATE_COL], y=a[TARGET_COL], line=dict(color=color(1)), showlegend=False), 1, 2)
    fig.update_layout(margin=dict(t=70))
    return style(fig, 340, "Series before and after the transforms")


def residual_figures(res: pd.DataFrame, acf_table: pd.DataFrame | None) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Residuals over time", "Distribution", "ACF of one-step errors"],
                        column_widths=[0.45, 0.25, 0.3])
    fig.add_trace(go.Scatter(x=res["ds"], y=res["residual"], mode="lines+markers", marker=dict(size=4),
                             line=dict(color=color(0)), showlegend=False), 1, 1)
    fig.add_hline(y=0, line=dict(color=_theme()["ref"], dash="dot"), row=1, col=1)
    fig.add_trace(go.Histogram(x=res["residual"], marker_color=color(0), showlegend=False, nbinsx=25), 1, 2)
    if acf_table is not None:
        fig.add_trace(go.Bar(x=acf_table["lag"][1:], y=acf_table["acf"][1:], marker_color=color(0), showlegend=False), 1, 3)
        b = acf_table["bound"].iloc[0]
        for y in (b, -b):
            fig.add_hline(y=y, line=dict(color=_theme()["alarm"], dash="dash", width=1), row=1, col=3)
    fig.update_layout(margin=dict(t=50))
    return style(fig, 340)
