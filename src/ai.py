"""
AI narrative and chat assistant, powered by Claude (Anthropic API).

- `results_context()` turns the run's numbers into a compact text summary.
- `narrative()` streams an "explain these results" write-up.
- `chat()` streams answers about the results or forecasting in general.

The API key is never in the code. The UI passes in either the owner's key
(`.streamlit/secrets.toml` or the ANTHROPIC_API_KEY environment variable,
local only) or a key the visitor pasted into the AI tab for this session.
"""

from collections.abc import Iterator

import anthropic
import pandas as pd

from src.settings import MODES

MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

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


def client(api_key: str | None) -> anthropic.Anthropic:
    """A client from the given key, or from the environment / `ant auth login` profile."""
    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def _stream(api: anthropic.Anthropic, system: str, messages: list[dict], effort: str) -> Iterator[str]:
    """Yield text as it arrives; friendly messages instead of tracebacks."""
    try:
        with api.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            system=system,
            messages=messages,
            output_config={"effort": effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",  # if Claude Opus declines, the API retries on a fallback model
        ) as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            yield "\n\n_The model declined to answer this request._"
        elif final.stop_reason == "max_tokens":
            yield "\n\n_(The answer was cut off at the length limit.)_"
    except anthropic.AuthenticationError:
        yield "**The API key was rejected.** Check that it is correct and active in the Anthropic Console."
    except anthropic.PermissionDeniedError:
        yield "**This API key doesn't have access to the model.** Check your Anthropic Console account."
    except anthropic.RateLimitError:
        yield "**Rate limit reached.** Wait a minute and try again."
    except anthropic.APIConnectionError:
        yield "**Could not reach the Anthropic API.** Check your internet connection."
    except anthropic.APIStatusError as e:
        yield f"**API error {e.status_code}:** {e.message}"


def narrative(api: anthropic.Anthropic, context: str) -> Iterator[str]:
    system = f"{TUTOR_SYSTEM}\n\n# Current results\n\n{context}"
    return _stream(api, system, [{"role": "user", "content": NARRATIVE_PROMPT}], effort="medium")


def chat(api: anthropic.Anthropic, history: list[dict], context: str | None) -> Iterator[str]:
    """`history` is [{"role": "user"|"assistant", "content": str}, ...] ending with the user's question."""
    system = TUTOR_SYSTEM + (f"\n\n# Current results\n\n{context}" if context else
                             "\n\n# Current results\n\nNo model run yet in this session.")
    return _stream(api, system, history, effort="low")
