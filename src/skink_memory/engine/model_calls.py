"""MilaMem's model calls, counted for usage reporting.

Every LLM and embedding call MilaMem makes goes through this module, so usage
is counted in one place and the call sites stay unaware of it. To report usage
the same way in another memory system:

1. Route its model calls through wrappers like `completion` and `embedding`.
2. Decorate its operation methods with `counted`, so calls made while an
   operation runs are added to that system's `UsageCounter`.
3. Return `self._usage.totals()` from `model_usage()`.

Work the system hands to its own threads must run in `contextvars.copy_context()`
so it still reaches the counter (see `design/consolidation/lifecycle.py`).
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, TypeVar

from skink_memory.engine import ai_history
from skink_memory.engine.heams_api.api import UsageCounter

_active_counter: ContextVar[UsageCounter | None] = ContextVar(
    "milamem_usage_counter", default=None
)

_Method = TypeVar("_Method", bound=Callable[..., Any])


@contextmanager
def counting(counter: UsageCounter) -> Iterator[None]:
    """Count model calls made in this context on `counter`."""

    token = _active_counter.set(counter)
    try:
        yield
    finally:
        _active_counter.reset(token)


def counted(method: _Method) -> _Method:
    """Count the model calls of a method on its system's `_usage` counter.
    Skink: and note the memories they show in its `ai_history`."""

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with counting(self._usage), ai_history.noting(getattr(self, "ai_history", None)):
            return method(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


# Skink: the model id that means "ask the client". The server installs a
# completer that sends MCP sampling requests to the app, which answers with
# the model goose is set to use; the engine never holds a provider or a key.
CLIENT_MODEL = "client"

Completer = Callable[[str, list[dict[str, str]]], str]
_client_completer: Completer | None = None


class ModelUnavailable(RuntimeError):
    """No client model answered."""


def set_client_completer(completer: Completer | None) -> None:
    global _client_completer
    _client_completer = completer


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _client_completion(kwargs: dict[str, Any]) -> Any:
    """Asks the client's model, which has no structured output: the schema goes
    in the system prompt and the reply is checked against it here."""

    completer = _client_completer
    if completer is None:
        raise ModelUnavailable("no client model")
    system_parts: list[str] = []
    messages: list[dict[str, str]] = []
    for message in kwargs["messages"]:
        role = message["role"] if isinstance(message, dict) else message.role
        content = message["content"] if isinstance(message, dict) else message.content
        if role == "system":
            system_parts.append(str(content))
        else:
            messages.append({"role": role, "content": str(content)})
    response_format = kwargs.get("response_format")
    if response_format is not None:
        system_parts.append(
            "Reply with only a JSON object that matches this JSON Schema, and nothing else:\n"
            + json.dumps(response_format.model_json_schema())
        )
    text = ai_history.asked(lambda: completer("\n\n".join(system_parts), messages)).strip()
    parsed = None
    if response_format is not None:
        fenced = _FENCE.match(text)
        parsed = response_format.model_validate_json(fenced.group(1) if fenced else text)
        text = parsed.model_dump_json()
    message = SimpleNamespace(role="assistant", content=text, parsed=parsed)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def completion(**kwargs: Any) -> Any:
    """`any_llm.completion`, or the client's model for `CLIENT_MODEL`; counted."""

    if kwargs.get("model") == CLIENT_MODEL:
        response = _client_completion(kwargs)
    else:
        import any_llm

        response = any_llm.completion(**kwargs)
    counter = _active_counter.get()
    if counter is not None:
        counter.add_completion(response, kwargs.get("model"))
    return response


def embedding(**kwargs: Any) -> Any:
    """`any_llm.embedding`, counted."""

    import any_llm

    response = any_llm.embedding(**kwargs)
    counter = _active_counter.get()
    if counter is not None:
        counter.add_embedding(response, kwargs.get("model"))
    return response


def is_counting() -> bool:
    """Whether calls made here are counted, to skip work done only for counting."""

    return _active_counter.get() is not None


def count_local_embedding(model: str, input_tokens: int) -> None:
    """Count an in-process embedding batch; local models are priced at $0."""

    counter = _active_counter.get()
    if counter is not None:
        counter.add("embedding", model, input_tokens=input_tokens, local=True)


__all__ = [
    "CLIENT_MODEL",
    "ModelUnavailable",
    "completion",
    "count_local_embedding",
    "counted",
    "counting",
    "embedding",
    "is_counting",
    "set_client_completer",
]
