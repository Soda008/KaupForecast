"""
KaupForecast's look: black + KaupTrader neon green (all text green, every
button green with black text), the fehu rune (ᚠ, "wealth") as the logo,
splash screen and loading animation, and the colorblind mode.

- `apply()`        once per run, at the top of the page: CSS, logo, splash.
- `header()`       the glowing title.
- `loading(text)`  context manager: a pulsing fehu and Nordic sayings (runes or
                   Finnish + English; see ui/quotes.py), a new one every 30 seconds.
- `colorblind()`   is colorblind mode on for this visitor?

The base colors live in .streamlit/config.toml. Colorblind mode keeps the
green interface (bright green on black reads well for every kind of color
blindness) and changes the charts: see src/plots.py.
"""

import base64
import html
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import streamlit as st

from src import plots
from ui import data_source, quotes

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FEHU = ASSETS / "fehu.png"
ICON = ASSETS / "fehu_icon.png"
RUNE_FONT = ASSETS / "fonts" / "NotoSansRunic-Subset.ttf"  # SIL OFL, see NotoSansRunic-OFL.txt
NEON = "#39FF14"
QUOTE_SECONDS = 30
# every kind of Streamlit button, incl. downloads, form submits and the file uploader's "Browse files"
BUTTONS = ('[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"], '
           '[data-testid="stBaseButton-tertiary"], [data-testid="stBaseButton-primaryFormSubmit"], '
           '[data-testid="stBaseButton-secondaryFormSubmit"], [data-testid="stFileUploaderDropzone"] button, '
           '[data-testid="stPopoverButton"]')


@cache
def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _img(height: int, cls: str = "") -> str:
    return f'<img class="{cls}" src="data:image/png;base64,{_b64(FEHU)}" style="height:{height}px" alt="ᚠ">'


def colorblind() -> bool:
    return bool(st.session_state.get("colorblind", False))


def _cursor(accent: str) -> str:
    """A crosshair cursor that shows on black: accent-colored lines with a dark outline, hotspot in the middle."""
    lines = "M12 1v8M12 15v8M1 12h8M15 12h8"
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='24' height='24'>"
           f"<path d='{lines}' stroke='#000' stroke-width='4' stroke-linecap='round'/>"
           f"<path d='{lines}' stroke='{accent}' stroke-width='2' stroke-linecap='round'/>"
           f"<circle cx='12' cy='12' r='1.6' fill='{accent}' stroke='#000' stroke-width='1'/></svg>")
    return "url(\"data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode() + "\") 12 12, crosshair"


def _css(accent: str) -> str:
    fehu = f"url(data:image/png;base64,{_b64(ICON)})"
    return f"""
<style>
@font-face {{ font-family: "KF Runic"; font-display: block;
             src: url(data:font/ttf;base64,{_b64(RUNE_FONT)}) format("truetype"); }}
:root {{ --kf-accent: {accent}; }}
.kf-title {{ display: flex; align-items: center; gap: .7rem; margin-bottom: .2rem; }}
.kf-title img {{ filter: drop-shadow(0 0 10px var(--kf-accent)); }}
.kf-title h1 {{ color: var(--kf-accent); margin: 0; padding: 0; font-weight: 800; letter-spacing: .03em;
               text-shadow: 0 0 12px color-mix(in srgb, var(--kf-accent) 55%, transparent); }}

/* charts: Plotly's thin black crosshair vanishes on black, so draw a visible one */
.js-plotly-plot .plotly .cursor-crosshair {{ cursor: {_cursor(accent)} !important; }}

/* every button: green with black text (the label sits in its own <p>, so color that too) */
{_each(BUTTONS, "")} {{ background: var(--kf-accent) !important; border-color: var(--kf-accent) !important;
    color: #000 !important; font-weight: 700; }}
{_each(BUTTONS, " *")} {{ color: #000 !important; }}
{_each(BUTTONS, ":hover")} {{ box-shadow: 0 0 14px var(--kf-accent); filter: brightness(1.08); }}
{_each(BUTTONS, ":disabled")} {{ opacity: .4; box-shadow: none; }}

/* text outside buttons is green (config.toml); alerts too, keeping their tinted backgrounds */
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] li,
[data-testid="stAlertContainer"] strong {{ color: var(--kf-accent) !important; }}
button[role="tab"][aria-selected="true"] {{ color: var(--kf-accent) !important; }}
div[data-baseweb="tab-highlight"] {{ background-color: var(--kf-accent) !important; }}
[data-testid="stProgress"] div[role="progressbar"] > div > div {{ background-color: var(--kf-accent) !important; }}

/* loading: a pulsing fehu replaces Streamlit's spinner and the running-man icon */
@keyframes kf-pulse {{
  0%, 100% {{ opacity: .35; filter: drop-shadow(0 0 2px var(--kf-accent)); }}
  50%      {{ opacity: 1;   filter: drop-shadow(0 0 14px var(--kf-accent)); }}
}}
.kf-loader {{ display: flex; align-items: center; gap: .8rem; padding: .3rem 0; color: var(--kf-accent); }}
.kf-loader img {{ animation: kf-pulse 1.4s ease-in-out infinite; flex: none; }}
.kf-loader {{ align-items: flex-start; border: 1px solid #222; border-radius: .6rem; padding: .8rem 1rem;
             background: #070707; margin: .4rem 0; }}
.kf-status {{ color: var(--kf-accent); font-weight: 700; }}
.kf-quotes {{ display: grid; }}
.kf-quote {{ grid-area: 1 / 1; opacity: 0; }}
.kf-runes {{ font-family: "KF Runic", "Segoe UI Historic", sans-serif; color: var(--kf-accent);
            font-size: 1.15rem; letter-spacing: .06em; line-height: 1.5; margin-top: .45rem; word-break: break-word;
            text-shadow: 0 0 8px color-mix(in srgb, var(--kf-accent) 45%, transparent); }}
.kf-latin {{ color: var(--kf-accent); font-size: 1.1rem; font-style: italic; margin-top: .45rem;
            text-shadow: 0 0 8px color-mix(in srgb, var(--kf-accent) 45%, transparent); }}
.kf-english {{ color: color-mix(in srgb, var(--kf-accent) 80%, #000); margin-top: .35rem; }}
.kf-source {{ color: color-mix(in srgb, var(--kf-accent) 55%, #000); font-size: .8rem; margin-top: .25rem; }}
[data-testid="stSpinnerIcon"] {{ border: none !important; width: 1.6rem !important; height: 1.6rem !important;
    background: {fehu} center / contain no-repeat; animation: kf-pulse 1.4s ease-in-out infinite !important; }}
[data-testid="stStatusWidgetRunningIcon"], [data-testid="stStatusWidgetRunningManIcon"],
[data-testid="stStatusWidgetNewYearsIcon"] {{ display: none !important; }}
[data-testid="stStatusWidget"]::before {{ content: ""; width: 1.3rem; height: 1.3rem; margin-right: .35rem;
    background: {fehu} center / contain no-repeat; animation: kf-pulse 1.4s ease-in-out infinite; }}

/* first-visit splash: the rune fades in on black, then out (like KaupTrader) */
@keyframes kf-splash {{ 0% {{ opacity: 1; }} 70% {{ opacity: 1; }} 100% {{ opacity: 0; visibility: hidden; }} }}
@keyframes kf-splash-rune {{ 0% {{ opacity: 0; transform: scale(.94); }} 40% {{ opacity: 1; transform: scale(1); }}
                            100% {{ opacity: 1; }} }}
.kf-splash {{ position: fixed; inset: 0; z-index: 999999; background: #000; display: flex;
    flex-direction: column; align-items: center; justify-content: center; gap: 1rem; pointer-events: none;
    animation: kf-splash 2.4s ease-in forwards; }}
.kf-splash img {{ animation: kf-splash-rune 1.4s ease-out forwards;
    filter: drop-shadow(0 0 22px var(--kf-accent)); }}
.kf-splash span {{ color: var(--kf-accent); font-size: 1.4rem; font-weight: 800; letter-spacing: .25em; }}
@media (prefers-reduced-motion: reduce) {{
  .kf-splash {{ display: none; }}
  .kf-loader img, [data-testid="stSpinnerIcon"], [data-testid="stStatusWidget"]::before,
  .kf-quote {{ animation: none !important; }}
  .kf-quote:first-child {{ opacity: 1; }}
}}
</style>"""


def apply() -> None:
    """Theme CSS and (once per visit, first-timers only) the splash screen."""
    plots.set_colorblind(colorblind())
    st.markdown(_css(NEON), unsafe_allow_html=True)
    if not st.session_state.get("_splashed") and not data_source.returning():
        st.session_state._splashed = True
        st.markdown(f'<div class="kf-splash">{_img(220)}<span>KAUPFORECAST</span></div>', unsafe_allow_html=True)


def header() -> None:
    st.markdown(f'<div class="kf-title">{_img(58)}<h1>KaupForecast</h1></div>', unsafe_allow_html=True)


def _each(selectors: str, suffix: str) -> str:
    """Append a suffix (e.g. ':hover') to every selector in a comma-separated list."""
    return ", ".join(s.strip() + suffix for s in selectors.split(","))


def _one_quote(raw: dict) -> str:
    q = {k: html.escape(v) for k, v in raw.items()}
    cls = "kf-runes" if quotes.is_runic(q["original"]) else "kf-latin"
    return (f'<div class="{cls}" lang="{q["lang"]}">{q["original"]}</div>'
            f'<div class="kf-english">{q["english"]}</div>'
            f'<div class="kf-source">— {q["source"]}</div>')


def _quote_html() -> str:
    """
    All quotes stacked in one spot; the browser cross-fades to the next every
    QUOTE_SECONDS (pure CSS, since Python is busy while the work runs).
    """
    items = quotes.shuffled()
    n, period = len(items), QUOTE_SECONDS * len(items)
    on, fade = 100 / n, 100 / period  # % of the cycle each quote is shown; ~1 s fade
    css = (f"<style>@keyframes kf-rotate-{n} {{ 0% {{ opacity: 0; }} {fade:.4f}% {{ opacity: 1; }} "
           f"{on - fade:.4f}% {{ opacity: 1; }} {on:.4f}% {{ opacity: 0; }} 100% {{ opacity: 0; }} }}</style>")
    body = "".join(f'<div class="kf-quote" style="animation: kf-rotate-{n} {period}s linear '
                   f'{i * QUOTE_SECONDS}s infinite both">{_one_quote(q)}</div>' for i, q in enumerate(items))
    return f'{css}<div class="kf-quotes">{body}</div>'


@contextmanager
def loading(text: str = "Working..."):
    """Show a pulsing fehu, the status message and a random Old Norse saying while the body runs."""
    slot = st.empty()
    slot.markdown(f'<div class="kf-loader">{_img(48)}<div><div class="kf-status">{html.escape(text)}</div>'
                  f'{_quote_html()}</div></div>', unsafe_allow_html=True)
    try:
        yield
    finally:
        slot.empty()
