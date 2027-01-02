"""The engine's model, answered by the app over MCP sampling.

The engine calls `ClientModel.complete` from a worker thread; the request goes
out on the server's own session, on its event loop. The app answers with the
model goose is set to use, so this server never holds a provider, a model id
or a key. Anything short of a text answer raises `ModelUnavailable`, and the
engine carries on as it does without a model.
"""

from __future__ import annotations

import asyncio
import concurrent.futures

import mcp.types as types
from mcp.server.session import ServerSession

from skink_memory.engine.ai_history import AI_META_KEY, ASKING, valid_ai
from skink_memory.engine.model_calls import ModelUnavailable

# Longer than a slow provider's answer, shorter than the app's own wait.
SAMPLING_TIMEOUT_S = 90.0
MAX_TOKENS = 2048

_SAMPLING = types.ClientCapabilities(sampling=types.SamplingCapability())


class ClientModel:
    def __init__(self, timeout_s: float = SAMPLING_TIMEOUT_S) -> None:
        self._timeout_s = timeout_s
        self._session: ServerSession | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind(self, session: ServerSession) -> None:
        """Called on the event loop, from each request the client sends."""
        self._session = session
        self._loop = asyncio.get_running_loop()

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        session, loop = self._session, self._loop
        if session is None or loop is None or not session.check_client_capability(_SAMPLING):
            raise ModelUnavailable("the client offers no model")
        if _running_loop() is loop:
            raise ModelUnavailable("asked from the event loop that would carry the request")
        future = asyncio.run_coroutine_threadsafe(_ask(session, system, messages), loop)
        try:
            result = future.result(timeout=self._timeout_s)
        except concurrent.futures.TimeoutError as error:
            future.cancel()
            raise ModelUnavailable("the client's model didn't answer in time") from error
        # The app names who answered only if it isn't who it said it would ask.
        asking, served = ASKING.get(), valid_ai((result.meta or {}).get(AI_META_KEY))
        if asking is not None and served is not None and served != asking.ai:
            asking.served = served
        if not isinstance(result.content, types.TextContent):
            raise ModelUnavailable("the client's model answered without text")
        return result.content.text


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


async def _ask(session: ServerSession, system: str, messages: list[dict[str, str]]) -> types.CreateMessageResult:
    return await session.create_message(
        messages=[
            types.SamplingMessage(
                role=message["role"],
                content=types.TextContent(type="text", text=message["content"]),
            )
            for message in messages
        ],
        max_tokens=MAX_TOKENS,
        system_prompt=system or None,
    )
