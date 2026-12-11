"""
One way to draw every Plotly chart: full width, our own dark styling (not
Streamlit's theme), and drag-a-box-to-zoom. Double-click resets the view.
"""

import streamlit as st

CONFIG = {
    "displaylogo": False,
    "scrollZoom": False,          # the page scrolls normally; zoom is drag-a-box
    "doubleClick": "reset+autosize",
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

ZOOM_HINT = "Tip: drag a box over any chart to zoom in; double-click to zoom back out."


def show_static(fig, where=st) -> None:
    """A small chart that isn't interactive (e.g. the start-screen previews)."""
    where.plotly_chart(fig, width="stretch", theme=None, config={"staticPlot": True})


def show(fig, where=st) -> None:
    """Draw `fig` in `where` (st, a column or a container)."""
    where.plotly_chart(fig, width="stretch", theme=None, config=CONFIG)
