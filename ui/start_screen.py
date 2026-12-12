"""
Start screen for first-time visitors: one card per sample dataset (with a
mini chart of the series) plus an upload card. Picking one opens the app.
The "I've been here before" switch skips this screen from then on.
"""

import streamlit as st

from src import plots
from src.settings import SAMPLE_DATASETS
from ui import charts, data_source
from ui.tooltips import TIPS

PER_ROW = 3


def render() -> None:
    head, switch = st.columns([4, 1.3], vertical_alignment="bottom")
    head.subheader("Pick a dataset to forecast")
    switch.toggle("I've been here before", key=data_source.RETURNING, bind="query-params",
                  persist_state="session", on_change=data_source.returning_changed, help=TIPS["returning"])
    st.caption(f"{len(SAMPLE_DATASETS)} real datasets to practice on, or upload your own time series. You can "
               "switch data any time from the bar at the top of the app.")

    names = list(SAMPLE_DATASETS)
    cards = [("sample", n) for n in names] + [("upload", None)]
    for start in range(0, len(cards), PER_ROW):
        for col, (kind, name) in zip(st.columns(PER_ROW), cards[start:start + PER_ROW]):
            with col.container(border=True, height="stretch"):
                if kind == "sample":
                    _sample_card(name)
                else:
                    _upload_card()


def _sample_card(name: str) -> None:
    title, _, period = name.partition(" (")
    st.markdown(f"**{title}**")
    st.caption(f"({period}  \n{SAMPLE_DATASETS[name]['description']}")
    dates, values = data_source.sample_preview(name)
    charts.show_static(plots.sparkline(dates, values))
    st.button("Forecast this", key=f"pick_{name}", on_click=data_source.choose_sample, args=(name,),
              type="primary", width="stretch", help=TIPS["pick_sample"])


def _upload_card() -> None:
    st.markdown("**Your own data**")
    st.caption("A CSV with a date column and a numeric column. Add a series-id column (e.g. 'store') to "
               "forecast many series at once.")
    st.file_uploader("Upload a CSV", type=["csv"], key="start_upload", on_change=data_source.store_upload,
                     args=("start_upload",), help=TIPS["upload"], label_visibility="collapsed")
    for name in data_source.uploads():  # earlier uploads this session
        st.button(f"📄 {name}", key=f"open_upload_{name}", on_click=data_source.choose_upload, args=(name,),
                  width="stretch", help=TIPS["open_upload"])
