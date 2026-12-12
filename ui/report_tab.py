"""
Report tab: choose the format (PDF by default) and the sections, then
download a printable report of the data, settings and results.
"""

import streamlit as st

from src import report, report_figures
from src.settings import ID_COL, MODES
from ui import brand, results_tab, summary
from ui.tooltips import TIPS


def _content(results: dict, df, dataset: dict, config: dict, models: list[dict], eda: dict, notes: list[str]) -> dict:
    content = {
        "title": st.session_state.get("report_title") or "Forecasting report",
        "dataset": dataset["name"],
        "data_text": summary.data_text(df, dataset, config),
        "history_png": report_figures.history_png(df),
        "eda_text": summary.eda_text(eda or {}),
        "settings_text": summary.settings_text(config, models),
        "models_table": summary.models_table(models),
        "narrative": st.session_state.get("narrative"),
        "narrative_by": st.session_state.get("narrative_by"),
        "notes": list(notes) + [f"{k}: {v}" for k, v in (results or {}).get("errors", {}).items()],
    }
    if not results:
        return content
    board = results["leaderboard"].copy()
    board["mode"] = board["mode"].map(MODES)
    content["leaderboard"] = board.drop(columns=["folds"], errors="ignore").head(20)
    content["leaderboard_caption"] = (f"Averaged over {int(results['leaderboard']['folds'].max())} backtest folds; "
                                      f"ranked by {config['rank_metric']} (lower is better) within each horizon "
                                      "strategy. One-step results use the real value of every previous period, "
                                      "so they are not compared with multi-period forecasts.")
    model, mode = results_tab.best(results)
    uid = sorted(df[ID_COL].unique())[0]
    table = summary.best_forecast_table(results)
    if table is not None:
        f_model, f_mode = summary.forecast_choice(results)
        content["forecast_png"] = report_figures.forecast_png(df, results["forecast"], f_model, f_mode, uid, config["levels"])
        content["forecast_caption"] = (f"{f_model} ({MODES[f_mode]}). Darker shading = model-based interval, "
                                       "paler shading = conformal interval.")
        content["forecast_table"] = table.drop(columns="model")
    content["backtest_png"] = report_figures.backtest_png(df, results["cv"], model, mode, uid)
    top = list(zip(results["leaderboard"]["model"], results["leaderboard"]["mode"]))[:8]
    content["spread_png"] = report_figures.spread_png(results["per_fold"], config["rank_metric"], top)
    cov = results["coverage"].copy()
    cov["mode"] = cov["mode"].map(MODES)
    content["coverage"] = cov.dropna(axis=1, how="all")
    content["residual_text"] = summary.residual_text(results)
    return content


def render(results, df, dataset, config, models, eda, notes) -> None:
    st.caption("What goes in the printed report is up to you: pick the sections and the file type.")
    c = st.columns([2, 1])
    c[0].text_input("Report title", value="Forecasting report", key="report_title")
    fmt = c[1].selectbox("File type", list(report.FORMATS), index=0, key="report_format")
    defaults = list(report.SECTIONS) if results else ["summary", "eda", "settings", "notes"]
    sections = st.multiselect("Sections", list(report.SECTIONS), default=defaults, format_func=report.SECTIONS.get,
                              key=f"report_sections_{bool(results)}")
    if not results:
        st.info("Run the models to add the leaderboard, forecasts and diagnostics to the report.")
    if "narrative" in sections and not st.session_state.get("narrative"):
        st.caption("Tip: generate the AI narrative in the AI Assistant tab to include it.")
    if st.button("Build report", type="primary", help=TIPS["build_report"]):
        with brand.loading("Building the report..."):
            content = _content(results, df, dataset, config, models, eda, notes)
            blocks = report.build_blocks(content, sections)
            ext, mime = report.FORMATS[fmt]
            st.session_state.report_file = (report.render(blocks, fmt, content["title"]), ext, mime)
    if st.session_state.get("report_file"):
        data, ext, mime = st.session_state.report_file
        st.download_button(f"Download report (.{ext})", data, f"forecast_report.{ext}", mime, type="primary",
                           help=TIPS["download_report"])
        if ext == "html":
            st.caption("Open the HTML file in a browser and use Print → Save as PDF for a print layout.")
