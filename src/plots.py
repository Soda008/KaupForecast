"""
Plotly figures. Each function takes dataframes and returns a figure; no
Streamlit code here, so plots can be reused or tested on their own.
"""

import plotly.graph_objects as go
from plotly.colors import qualitative

from src.settings import DATE_COL, TARGET_COL

ACTUAL_COLOR = "#333333"
PALETTE = qualitative.Plotly


def _base_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(title=title, template="plotly_white", hovermode="x unified",
                      height=420, xaxis_title="Date", yaxis_title="Value",
                      legend=dict(orientation="h", y=-0.2))
    return fig


def _actual_trace(df) -> go.Scatter:
    return go.Scatter(x=df[DATE_COL], y=df[TARGET_COL], name="Actual",
                      mode="lines", line=dict(color=ACTUAL_COLOR, width=1.5))


def _add_cutoff_lines(fig: go.Figure, cv) -> None:
    for cutoff in cv["cutoff"].unique():
        fig.add_vline(x=cutoff, line=dict(color="gray", width=1, dash="dot"))


def history_figure(df) -> go.Figure:
    """The prepared series on its own."""
    fig = go.Figure(_actual_trace(df))
    return _base_layout(fig, "Time series")


def backtest_figure(df, cv, model: str, color: str = PALETTE[0]) -> go.Figure:
    """Actual vs one model's backtest forecasts; dotted lines mark each window's cutoff."""
    fig = go.Figure(_actual_trace(df))
    for i, (_, window) in enumerate(cv.groupby("cutoff")):
        fig.add_trace(go.Scatter(x=window[DATE_COL], y=window[model], mode="lines+markers",
                                 name=f"{model} (backtest)", legendgroup=model, showlegend=i == 0,
                                 line=dict(color=color, width=2), marker=dict(size=4)))
    _add_cutoff_lines(fig, cv)
    return _base_layout(fig, f"{model}: actual vs backtest forecasts")


def future_figure(df, fc, models: list[str]) -> go.Figure:
    """History followed by each model's forecast of the next `horizon` periods."""
    fig = go.Figure(_actual_trace(df))
    for i, model in enumerate(models):
        fig.add_trace(go.Scatter(x=fc[DATE_COL], y=fc[model], mode="lines+markers",
                                 name=f"{model} (forecast)",
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                                 marker=dict(size=4)))
    return _base_layout(fig, "Future forecast")


def comparison_figure(df, cv, fc, models: list[str]) -> go.Figure:
    """
    Top models on one chart: dashed = backtest forecasts, solid = future forecast.
    """
    fig = go.Figure(_actual_trace(df))
    for i, model in enumerate(models):
        color = PALETTE[i % len(PALETTE)]
        for j, (_, window) in enumerate(cv.groupby("cutoff")):
            fig.add_trace(go.Scatter(x=window[DATE_COL], y=window[model], mode="lines",
                                     name=f"{model} (backtest)", legendgroup=model,
                                     showlegend=j == 0, line=dict(color=color, dash="dash")))
        if fc is not None and model in fc:
            fig.add_trace(go.Scatter(x=fc[DATE_COL], y=fc[model], mode="lines",
                                     name=f"{model} (forecast)", legendgroup=model,
                                     line=dict(color=color, width=2.5)))
    _add_cutoff_lines(fig, cv)
    return _base_layout(fig, "Top models compared")
