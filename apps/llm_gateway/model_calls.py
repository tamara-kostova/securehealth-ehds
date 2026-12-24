"""
Every model call of the gateway goes through `call_model`.

It records what the call cost (tokens as the server counted them, and time), so the
evaluation can compare one agent with a long context against several with short ones.
It also turns the two failures the callers treat differently into their own exceptions:
the prompt did not fit the context limit, or the model could not be reached at all.
"""

import contextlib
import time
from contextvars import ContextVar

WORKER, SUPERVISOR, SYNTHESIS = "worker", "supervisor", "synthesis"

_calls: ContextVar[list | None] = ContextVar("model_calls", default=None)


class ContextLimitError(Exception):
    """The prompt and the reply together are larger than the context limit."""

    def __init__(self, message: str, usage: dict | None = None):
        super().__init__(message)
        self.usage = usage or {}


class ModelUnavailable(Exception):
    """The model server cannot be reached, or refuses the key or the model name."""


@contextlib.contextmanager
def collect_calls():
    """Collect a record of each model call made inside the block."""
    calls: list[dict] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def _record(role: str, provider, usage, started: float, exceeded: bool = False) -> None:
    calls = _calls.get()
    if calls is None:
        return
    usage = usage if isinstance(usage, dict) else {}
    model = provider.model
    calls.append(
        {
            "role": role,
            "model": model if isinstance(model, str) else "",
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "cut_off": bool(usage.get("cut_off")),
            "context_exceeded": exceeded,
            "seconds": round(time.monotonic() - started, 2),
        }
    )


def call_model(role: str, provider, messages, tools=None, system=None, json_reply=False):
    """`provider.chat(...)`, recorded, with the failures described above made explicit.

    `json_reply` asks a local server for its JSON mode; other providers follow the prompt.
    """
    import openai

    started = time.monotonic()
    try:
        extra = {"json_reply": True} if json_reply else {}
        response = provider.chat(messages=messages, tools=tools, system=system, **extra)
    except ContextLimitError as exc:
        _record(role, provider, exc.usage, started, exceeded=True)
        raise
    except openai.BadRequestError as exc:
        # vLLM refuses a prompt that is larger than the window it was started with.
        if "context length" in str(exc).lower() or "context window" in str(exc).lower():
            _record(role, provider, None, started, exceeded=True)
            raise ContextLimitError(str(exc)[:200]) from exc
        raise
    except (
        openai.APIConnectionError,  # includes timeouts
        openai.AuthenticationError,
        openai.PermissionDeniedError,
        openai.NotFoundError,
        openai.RateLimitError,
        openai.InternalServerError,
    ) as exc:
        raise ModelUnavailable(f"{type(exc).__name__}: {exc}"[:200]) from exc
    _record(role, provider, getattr(response, "usage", None), started)
    return response
