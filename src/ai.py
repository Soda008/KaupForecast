"""
AI narrative and chat assistant. Bring your own key and model:
Anthropic (Claude) through its SDK, or any OpenAI-compatible API
(OpenAI, Google Gemini, OpenRouter, Groq, Mistral, Ollama, LM Studio...)
through the OpenAI SDK with that provider's base URL.

- `results_context()` turns the run's numbers into a compact text summary.
- `narrative()` streams an "explain these results" write-up.
- `chat()` streams answers about the results or forecasting in general.
- `plain_english()` rewrites one section of the app in everyday language.

No key is stored anywhere: the UI passes in the key the user pasted into
the AI tab, which lives only in their browser session.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import anthropic
import openai
import pandas as pd

from src.settings import MODES

TUTOR_SYSTEM = """You are the built-in assistant of a forecasting app that compares Nixtla models
(statsforecast, mlforecast, neuralforecast) with rolling-origin backtests.

You help in two ways:
1. Explain this app's results (the context below, if any) in plain language.
2. Answer general time-series forecasting questions (ARIMA, ETS, gradient boosting with lags,
   neural networks, cross-validation, conformal prediction, metrics such as MASE/sMAPE, etc.).

Guidelines:
- The audience is a data-science student or a business reader: be clear and concrete,
  define jargon briefly the first time, and keep answers short unless asked for depth.
- Base claims about these results only on the numbers in the context; if something isn't there,
  say so instead of guessing.
- When relevant, point to the official Nixtla docs (nixtlaverse.nixtla.io).
- Use Markdown. Prefer short paragraphs and small tables over long bullet lists."""

NARRATIVE_PROMPT = """Write a plain-language explanation of these forecasting results for someone
who will act on them. Cover, in this order and with short headings:

1. **Bottom line**: which model and horizon strategy to trust, and the expected size of errors in
   the data's units.
2. **How the models compared**: does the winner clearly beat the seasonal-naive benchmark? Is the
   gap large relative to the spread across backtest folds?
3. **Uncertainty**: do the prediction intervals hold their promised coverage? Note if there are too
   few backtest windows to judge, and what that means.
4. **Caveats**: data issues, residual autocorrelation, unstable models, anything surprising.
5. **Next steps**: two or three concrete things to try.

Keep it under 400 words. Use numbers from the context."""


def _table(df: pd.DataFrame | None, max_rows: int = 15, digits: int = 3) -> str:
    if df is None or df.empty:
        return "(none)"
    return df.head(max_rows).round(digits).to_markdown(index=False)


def results_context(summary: dict) -> str:
    """Compact, model-readable summary of the data, settings and results."""
    parts = [f"## Data\n{summary.get('data', '(no data loaded)')}"]
    if summary.get("settings"):
        parts.append(f"## Settings\n{summary['settings']}")
    if summary.get("eda"):
        parts.append(f"## Exploratory checks\n{summary['eda']}")
    if summary.get("leaderboard") is not None:
        board = summary["leaderboard"].copy()
        board["mode"] = board["mode"].map(MODES).fillna(board["mode"])
        parts.append("## Backtest leaderboard (lower is better; averaged over folds)\n" + _table(board))
    if summary.get("coverage") is not None:
        parts.append("## Prediction-interval coverage in the backtest (%) and average width\n"
                     + _table(summary["coverage"], digits=1))
    if summary.get("forecast") is not None:
        parts.append("## Future forecast of the best model\n" + _table(summary["forecast"], max_rows=30))
    if summary.get("residuals"):
        parts.append(f"## Residual check (best model)\n{summary['residuals']}")
    if summary.get("errors"):
        parts.append("## Libraries that failed\n" + "\n".join(f"- {k}: {v}" for k, v in summary["errors"].items()))
    return "\n\n".join(parts)


CUSTOM = "Custom (OpenAI-compatible URL)"

# provider -> (base URL for the OpenAI SDK, or None for Anthropic; suggested model; key page)
PROVIDERS = {
    "Anthropic (Claude)": (None, "claude-opus-5-5", "https://console.anthropic.com/settings/keys"),
    "OpenAI": ("https://api.openai.com/v1", "", "https://platform.openai.com/api-keys"),
    "Google Gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "",
                      "https://aistudio.google.com/apikey"),
    "OpenRouter (many models)": ("https://openrouter.ai/api/v1", "", "https://openrouter.ai/keys"),
    "Groq": ("https://api.groq.com/openai/v1", "", "https://console.groq.com/keys"),
    "Mistral": ("https://api.mistral.ai/v1", "", "https://console.mistral.ai/api-keys"),
    CUSTOM: ("http://localhost:11434/v1", "", ""),  # default: a local Ollama server
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Connection:
    provider: str
    api_key: str
    model: str
    base_url: str | None = None

    @property
    def is_anthropic(self) -> bool:
        return self.provider == "Anthropic (Claude)"

    def client(self):
        if self.is_anthropic:
            return anthropic.Anthropic(api_key=self.api_key)
        # local servers (Ollama, LM Studio) ignore the key but the SDK requires one
        return openai.OpenAI(api_key=self.api_key or "not-needed", base_url=self.base_url)


def list_models(conn: Connection) -> list[str]:
    """Model ids the key can use (empty if the provider can't list them)."""
    try:
        ids = [m.id for m in conn.client().models.list()]
    except Exception:
        return []
    return sorted(ids, key=lambda m: m.removeprefix("models/"))


def _anthropic_stream(conn: Connection, system: str, messages: list[dict], effort: str) -> Iterator[str]:
    params = dict(model=conn.model, max_tokens=16000, system=system, messages=messages)
    api = conn.client()
    if conn.model.startswith("claude-opus-5"):
        # effort + server-side fallback (if Opus declines, the API retries on a fallback model)
        stream_cm = api.beta.messages.stream(**params, output_config={"effort": effort},
                                             betas=[FALLBACK_BETA], fallbacks="default")
    else:
        stream_cm = api.messages.stream(**params)
    with stream_cm as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n\n_The model declined to answer this request._"
    elif final.stop_reason == "max_tokens":
        yield "\n\n_(The answer was cut off at the length limit.)_"


def _openai_stream(conn: Connection, system: str, messages: list[dict]) -> Iterator[str]:
    stream = conn.client().chat.completions.create(
        model=conn.model, stream=True,
        messages=[{"role": "system", "content": system}, *messages],
    )
    finish = None
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta and choice.delta.content:
            yield choice.delta.content
        finish = choice.finish_reason or finish
    if finish == "length":
        yield "\n\n_(The answer was cut off at the length limit.)_"
    elif finish == "content_filter":
        yield "\n\n_The provider's content filter stopped this answer._"


def _detail(e) -> str:
    """The provider's own error message, when the body has one (e.g. Gemini's 'API key not valid')."""
    body = e.body[0] if isinstance(e.body, list) and e.body else e.body
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return e.message


def _stream(conn: Connection, system: str, messages: list[dict], effort: str) -> Iterator[str]:
    """Yield text as it arrives; friendly messages instead of tracebacks."""
    lib = anthropic if conn.is_anthropic else openai
    try:
        if conn.is_anthropic:
            yield from _anthropic_stream(conn, system, messages, effort)
        else:
            yield from _openai_stream(conn, system, messages)
    except lib.AuthenticationError:
        yield f"**The API key was rejected by {conn.provider}.** Check that it is correct and active."
    except lib.PermissionDeniedError:
        yield f"**This key doesn't have access to `{conn.model}`.** Check your {conn.provider} account."
    except lib.NotFoundError:
        yield f"**Model `{conn.model}` was not found at {conn.provider}.** Pick another model."
    except lib.RateLimitError:
        yield "**Rate limit or quota reached.** Wait a minute, or check your plan's credits."
    except lib.APIConnectionError:
        yield f"**Could not reach {conn.provider}.** Check the internet connection (or the base URL)."
    except lib.APIStatusError as e:
        yield f"**API error {e.status_code} from {conn.provider}:** {_detail(e)}"


def narrative(conn: Connection, context: str) -> Iterator[str]:
    system = f"{TUTOR_SYSTEM}\n\n# Current results\n\n{context}"
    return _stream(conn, system, [{"role": "user", "content": NARRATIVE_PROMPT}], effort="medium")


PLAIN_SYSTEM = """You translate forecasting and statistics output into plain, everyday English for
someone with no statistics background. Rules:
- No jargon. If a technical word is unavoidable, explain it in a few everyday words right away.
- Say what the numbers mean for a real decision ("expect to be off by about 40 passengers a month"),
  not how they were computed.
- One small everyday analogy is welcome if it genuinely helps.
- Under 150 words, short sentences, at most 4 bullet points. Use Markdown.
- Use only what is in the text you are given; never invent numbers."""


def plain_english(conn: Connection, topic: str, text: str) -> Iterator[str]:
    """Rewrite one section of the app (`text`, about `topic`) in everyday language."""
    prompt = f"Put this part of a forecasting app ({topic}) into plain English:\n\n{text}"
    return _stream(conn, PLAIN_SYSTEM, [{"role": "user", "content": prompt}], effort="low")


def chat(conn: Connection, history: list[dict], context: str | None) -> Iterator[str]:
    """`history` is [{"role": "user"|"assistant", "content": str}, ...] ending with the user's question."""
    system = TUTOR_SYSTEM + (f"\n\n# Current results\n\n{context}" if context else
                             "\n\n# Current results\n\nNo model run yet in this session.")
    return _stream(conn, system, history, effort="low")
