"""
Printable report in four formats: PDF (default), HTML, Word (.docx), Markdown.

A report is first assembled as a list of neutral blocks
    ("h1" | "h2", text), ("p", text), ("md", markdown), ("table", df), ("image", png, caption)
and then rendered by one function per format, so every format has the same content.
"""

import base64
import io
import os
from datetime import date

import markdown as md
import matplotlib
import pandas as pd

FORMATS = {
    "PDF": ("pdf", "application/pdf"),
    "HTML": ("html", "text/html"),
    "Word (.docx)": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "Markdown": ("md", "text/markdown"),
}

SECTIONS = {
    "summary": "Data summary",
    "eda": "Exploratory checks (stationarity, trend/seasonality strength)",
    "settings": "Settings and models (with hyperparameters)",
    "leaderboard": "Leaderboard",
    "forecast": "Forecast chart and table (best model)",
    "backtest": "Backtest chart (best model)",
    "spread": "Error spread across folds",
    "coverage": "Prediction-interval coverage",
    "residuals": "Residual diagnostics (best model)",
    "narrative": "AI narrative (if generated)",
    "notes": "Data-cleaning notes and errors",
}


def _fmt_table(df: pd.DataFrame) -> pd.DataFrame:
    """Round numbers and stringify everything for rendering."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.1f}")
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        else:
            out[col] = out[col].map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    return out


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def to_markdown(blocks: list) -> bytes:
    lines = []
    for kind, *rest in blocks:
        if kind == "h1":
            lines.append(f"# {rest[0]}\n")
        elif kind == "h2":
            lines.append(f"## {rest[0]}\n")
        elif kind in ("p", "md"):
            lines.append(f"{rest[0]}\n")
        elif kind == "table":
            lines.append(_fmt_table(rest[0]).to_markdown(index=False) + "\n")
        elif kind == "image":
            b64 = base64.b64encode(rest[0]).decode()
            lines.append(f"![{rest[1]}](data:image/png;base64,{b64})\n")
    return "\n".join(lines).encode("utf-8")


def to_html(blocks: list, title: str) -> bytes:
    body = []
    for kind, *rest in blocks:
        if kind == "h1":
            body.append(f"<h1>{rest[0]}</h1>")
        elif kind == "h2":
            body.append(f"<h2>{rest[0]}</h2>")
        elif kind == "p":
            body.append(f"<p>{rest[0]}</p>")
        elif kind == "md":
            body.append(md.markdown(rest[0], extensions=["tables"]))
        elif kind == "table":
            body.append(_fmt_table(rest[0]).to_html(index=False, border=0, classes="tbl"))
        elif kind == "image":
            b64 = base64.b64encode(rest[0]).decode()
            body.append(f'<figure><img src="data:image/png;base64,{b64}" alt="{rest[1]}"><figcaption>{rest[1]}</figcaption></figure>')
    css = """body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:900px;margin:2rem auto;color:#222;line-height:1.45}
h1{border-bottom:2px solid #1f77b4}h2{margin-top:2rem;color:#1f4e79}
.tbl{border-collapse:collapse;font-size:.85rem;margin:.5rem 0}.tbl th,.tbl td{padding:4px 8px;border-bottom:1px solid #ddd;text-align:right}
.tbl th{background:#f3f6fa}img{max-width:100%}figcaption{font-size:.8rem;color:#666}
@media print{h2{page-break-after:avoid}figure{page-break-inside:avoid}}"""
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head><body>{''.join(body)}</body></html>"
    return html.encode("utf-8")


def to_docx(blocks: list) -> bytes:
    from docx import Document
    from docx.shared import Inches, Pt

    doc = Document()
    doc.styles["Normal"].font.size = Pt(10)
    for kind, *rest in blocks:
        if kind == "h1":
            doc.add_heading(rest[0], level=0)
        elif kind == "h2":
            doc.add_heading(rest[0], level=1)
        elif kind == "p":
            doc.add_paragraph(rest[0])
        elif kind == "md":
            _md_to_docx(doc, rest[0])
        elif kind == "table":
            t = _fmt_table(rest[0])
            table = doc.add_table(rows=1, cols=len(t.columns))
            table.style = "Light Grid Accent 1"
            for cell, col in zip(table.rows[0].cells, t.columns):
                cell.text = str(col)
            for _, row in t.iterrows():
                for cell, value in zip(table.add_row().cells, row):
                    cell.text = value
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(7.5)
        elif kind == "image":
            doc.add_picture(io.BytesIO(rest[0]), width=Inches(6.3))
            doc.add_paragraph(rest[1]).runs[0].italic = True
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _md_to_docx(doc, text: str) -> None:
    """Headings, bullets and **bold** are enough for the AI narrative."""
    import re
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            doc.add_heading(s.lstrip("#").strip(), level=2)
            continue
        style = "List Bullet" if s[:2] in ("- ", "* ") else None
        s = s[2:] if style else s
        p = doc.add_paragraph(style=style)
        for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", s)):
            p.add_run(part).bold = i % 2 == 1


def to_pdf(blocks: list, title: str) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    fonts = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdf = FPDF(format="Letter")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_font("DejaVu", "", os.path.join(fonts, "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", os.path.join(fonts, "DejaVuSans-Bold.ttf"))
    pdf.add_font("DejaVu", "I", os.path.join(fonts, "DejaVuSans-Oblique.ttf"))
    pdf.set_title(title)
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin
    for i, (kind, *rest) in enumerate(blocks):
        next_kind = blocks[i + 1][0] if i + 1 < len(blocks) else None
        if kind == "h1":
            pdf.set_font("DejaVu", "B", 18)
            pdf.multi_cell(width, 10, rest[0], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif kind == "h2":
            # keep a heading with what follows it (charts need ~100 mm)
            if pdf.get_y() > pdf.h - (115 if next_kind == "image" else 60):
                pdf.add_page()
            pdf.ln(3)
            pdf.set_font("DejaVu", "B", 13)
            pdf.set_text_color(31, 78, 121)
            pdf.multi_cell(width, 8, rest[0], new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(0, 0, 0)
        elif kind == "p":
            pdf.set_font("DejaVu", "", 9.5)
            pdf.multi_cell(width, 5, rest[0], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif kind == "md":
            _md_to_pdf(pdf, rest[0], width)
        elif kind == "table":
            t = _fmt_table(rest[0])
            pdf.set_font("DejaVu", "", 6.5 if len(t.columns) > 8 else 7.5)
            with pdf.table(headings_style=FontFace(emphasis="BOLD", fill_color=(235, 241, 248)),
                           line_height=4.2, text_align="RIGHT", width=width) as table:
                table.row([str(c) for c in t.columns])
                for _, r in t.iterrows():
                    table.row(list(r))
            pdf.ln(2)
        elif kind == "image":
            if pdf.get_y() > pdf.h - 95:
                pdf.add_page()
            pdf.image(io.BytesIO(rest[0]), w=width, x=pdf.l_margin)
            pdf.set_font("DejaVu", "I", 8)
            pdf.multi_cell(width, 4, rest[1], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
    return bytes(pdf.output())


def _md_to_pdf(pdf, text: str, width: float) -> None:
    for line in text.splitlines():
        s = line.strip()
        if not s:
            pdf.ln(1.5)
            continue
        if s.startswith("#"):
            pdf.set_font("DejaVu", "B", 10.5)
            pdf.multi_cell(width, 6, s.lstrip("#").strip(), new_x="LMARGIN", new_y="NEXT")
            continue
        pdf.set_font("DejaVu", "", 9.5)
        bullet = s[:2] in ("- ", "* ")
        s = ("•  " + s[2:]) if bullet else s
        pdf.multi_cell(width, 5, s, markdown=True, new_x="LMARGIN", new_y="NEXT")


# ---------------------------------------------------------------------------
# Assemble
# ---------------------------------------------------------------------------
def build_blocks(content: dict, sections: list[str]) -> list:
    """`content` is prepared by the UI (tables, images, texts); `sections` picks what to include."""
    blocks = [("h1", content["title"]),
              ("p", f"Generated {date.today():%B %d, %Y} with the Nixtla Forecasting App. "
                    f"Dataset: {content['dataset']}.")]
    add = blocks.append
    if "summary" in sections:
        add(("h2", "Data summary"))
        add(("p", content["data_text"]))
        if content.get("history_png"):
            add(("image", content["history_png"], "The series used for modeling."))
    if "eda" in sections and content.get("eda_text"):
        add(("h2", "Exploratory checks"))
        add(("md", content["eda_text"]))
    if "settings" in sections:
        add(("h2", "Settings and models"))
        add(("md", content["settings_text"]))
        add(("table", content["models_table"]))
    if "leaderboard" in sections and content.get("leaderboard") is not None:
        add(("h2", "Leaderboard"))
        add(("p", content["leaderboard_caption"]))
        add(("table", content["leaderboard"]))
    if "forecast" in sections and content.get("forecast_png"):
        add(("h2", "Forecast"))
        add(("image", content["forecast_png"], content["forecast_caption"]))
        add(("table", content["forecast_table"]))
    if "backtest" in sections and content.get("backtest_png"):
        add(("h2", "Backtest"))
        add(("image", content["backtest_png"], "Backtest forecasts against the actual values; dotted lines mark each window's cutoff."))
    if "spread" in sections and content.get("spread_png"):
        add(("h2", "Error spread"))
        add(("image", content["spread_png"], "Each box shows the metric across backtest folds (windows)."))
    if "coverage" in sections and content.get("coverage") is not None and not content["coverage"].empty:
        add(("h2", "Prediction-interval coverage"))
        add(("p", "Share of backtest actuals inside each interval (should be close to the promised level) and the average width."))
        add(("table", content["coverage"]))
    if "residuals" in sections and content.get("residual_text"):
        add(("h2", "Residual diagnostics"))
        add(("md", content["residual_text"]))
    if "narrative" in sections and content.get("narrative"):
        add(("h2", "AI narrative"))
        add(("md", content["narrative"]))
        add(("p", f"Written by {content.get('narrative_by') or 'an AI model'} from the numbers above. "
                    "Check it against the tables."))
    if "notes" in sections and content.get("notes"):
        add(("h2", "Notes"))
        add(("md", "\n".join(f"- {n}" for n in content["notes"])))
    return blocks


def render(blocks: list, fmt: str, title: str) -> bytes:
    if fmt == "PDF":
        return to_pdf(blocks, title)
    if fmt == "HTML":
        return to_html(blocks, title)
    if fmt == "Word (.docx)":
        return to_docx(blocks)
    return to_markdown(blocks)
