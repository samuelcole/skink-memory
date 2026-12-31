"""The engine thinks with the client's model, over MCP sampling.

Each test plays the app: an MCP client that may answer `sampling/createMessage`.
The server never holds a provider, a model id or a key; `--llm client` means
"ask the client".
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
import anyio
import mcp.types as types

from conftest import mcp_client
from mcp.shared.memory import create_connected_server_and_client_session
from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import DEFAULT_EMBEDDING, engine_config
from skink_memory.engine import forgotten, model_calls, recall_strategies
from skink_memory.engine.milamem import MilaMemMemorySystem
from skink_memory.sampling import ClientModel
from skink_memory.server import build_server

FIRST = "My favourite colour is green."
SECOND = "My favorite color is green."


def _provenance(source: str = "user_turn") -> dict:
    page = source in ("observed", "inferred")
    provenance = {
        "source": source,
        "chat_id": "chat-1",
        "at": datetime.now(timezone.utc).isoformat(),
        "site": "https://example.com" if page else None,
        "fragment": None,
    }
    if source == "conversation":
        provenance["conversation"] = {"id": "talk-1", "title": "Lunch", "lines": [1, 2]}
    return provenance


async def _retain(session, content: str, source: str = "user_turn"):
    return await session.call_tool(
        "retain",
        {"content": content},
        meta={"skink/provenance": _provenance(source)},
    )


def _records(storage: Path) -> dict[str, dict]:
    store = json.loads((storage / "canonical.json").read_text())
    return {record["content"]: record for record in store["records"]}


def _ids_in(params: types.CreateMessageRequestParams) -> list[str]:
    text = "".join(
        message.content.text
        for message in params.messages
        if isinstance(message.content, types.TextContent)
    )
    return re.findall(r"id='([^']+)'", text)


def _reply(text: str) -> types.CreateMessageResult:
    return types.CreateMessageResult(
        role="assistant",
        content=types.TextContent(type="text", text=text),
        model="client-model",
    )


def _asks_whether_to_keep(system_prompt: str | None) -> bool:
    return "KeepVerdict" in (system_prompt or "")


KEEP = json.dumps({"keep": True, "reason": "scripted"})


def _asks_what_it_is_news_about(system_prompt: str | None) -> bool:
    return "SameThingVerdict" in (system_prompt or "")


NEWS_ABOUT_NOTHING = json.dumps(
    {"new_is_about": "scripted", "something_else": [1], "still_true": [], "changed": []}
)


class Model:
    """A scripted client model that records what it was asked.

    Every typed message is first judged worth keeping (test_keep_judge.py
    covers that); unless `judges_keep` is set, this model keeps everything
    and leaves those requests out of `requests`. It also calls nothing news
    about an earlier memory (test_newest_leads.py covers that).
    """

    def __init__(self, answer, *, judges_keep: bool = False):
        self.answer = answer
        self.judges_keep = judges_keep
        self.requests: list[types.CreateMessageRequestParams] = []

    async def __call__(self, context, params: types.CreateMessageRequestParams):
        if not self.judges_keep and _asks_whether_to_keep(params.systemPrompt):
            return _reply(KEEP)
        if _asks_what_it_is_news_about(params.systemPrompt):
            return _reply(NEWS_ABOUT_NOTHING)
        self.requests.append(params)
        return await self.answer(params)


def _verdict(relationship: str, winner_index: int):
    async def answer(params):
        ids = _ids_in(params)
        return _reply(
            json.dumps(
                {
                    "relationship": relationship,
                    "canonical_id": ids[winner_index],
                    "reasoning": "scripted",
                }
            )
        )

    return answer


async def test_a_near_duplicate_retain_asks_the_clients_model(tmp_path):
    # The newer record is listed first in the judged group.
    model = Model(_verdict("duplicate", 0))
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        assert not (await _retain(session, FIRST)).isError
        assert not (await _retain(session, SECOND)).isError

    assert len(model.requests) == 1
    request = model.requests[0]
    assert "JSON" in (request.systemPrompt or "")
    assert request.modelPreferences is None
    records = _records(tmp_path)
    assert _ids_in(request) == [records[SECOND]["id"], records[FIRST]["id"]]
    assert records[SECOND]["status"] == "active"
    assert records[FIRST]["status"] == "superseded"
    assert records[FIRST]["superseded_by"] == records[SECOND]["id"]


async def test_a_client_without_a_model_is_told_nothing_was_stored(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path, llm="client") as session:
        said = await _retain(session, FIRST)

    assert not said.isError and said.structuredContent["stored"] is False
    assert not (tmp_path / "canonical.json").exists()


async def test_a_save_that_failed_is_not_called_stored(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("the embedding model is missing")

    monkeypatch.setattr(MilaMemMemorySystem, "_retain_impl", fail)
    config = engine_config(llm="none", embedding=DEFAULT_EMBEDDING)
    memory = MilaMemMemorySystem(config=config, storage_dir=tmp_path)
    server = build_server(memory, AgentMapStore(tmp_path))
    async with create_connected_server_and_client_session(server) as session:
        said = await _retain(session, FIRST)

    assert said.structuredContent == {"stored": False, "reason": "The memory couldn't be saved."}


async def test_a_model_that_fails_leaves_the_retain_stored_as_typed(tmp_path):
    async def refuse(params):
        return types.ErrorData(code=-32603, message="The model could not answer.")

    async def garble(params):
        return _reply("Sure! These two look like the same memory.")

    for answer in (refuse, garble):
        storage = tmp_path / answer.__name__
        model = Model(answer)
        async with mcp_client(
            backend="milamem", storage=storage, llm="client", sampling_callback=model
        ) as session:
            assert not (await _retain(session, FIRST)).isError
            assert not (await _retain(session, SECOND)).isError

        assert len(model.requests) == 1
        records = _records(storage)
        assert records[FIRST]["status"] == "active"
        assert records[SECOND]["status"] == "active"


async def test_a_page_never_supersedes_what_the_user_said(tmp_path):
    # The model picks the page's memory (the newer, listed first) over the user's.
    model = Model(_verdict("conflict", 0))
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        assert not (await _retain(session, FIRST, "user_turn")).isError
        assert not (await _retain(session, SECOND, "observed")).isError

    assert len(model.requests) == 1
    records = _records(tmp_path)
    assert _ids_in(model.requests[0]) == [records[SECOND]["id"], records[FIRST]["id"]]
    assert records[FIRST]["status"] == "active"
    assert records[SECOND]["status"] == "active"


async def test_an_overheard_conversation_never_supersedes_what_the_user_said(tmp_path):
    model = Model(_verdict("conflict", 0))
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        assert not (await _retain(session, FIRST, "user_turn")).isError
        assert not (await _retain(session, SECOND, "conversation")).isError

    assert len(model.requests) == 1
    records = _records(tmp_path)
    assert records[FIRST]["status"] == "active"
    assert records[SECOND]["status"] == "active"


@pytest.mark.parametrize(
    ("older", "newer"), [("conversation", "observed"), ("inferred", "conversation")]
)
async def test_a_page_and_a_conversation_never_supersede_each_other(tmp_path, older, newer):
    model = Model(_verdict("conflict", 0))
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        assert not (await _retain(session, FIRST, older)).isError
        assert not (await _retain(session, SECOND, newer)).isError

    assert len(model.requests) == 1
    records = _records(tmp_path)
    assert records[FIRST]["status"] == "active"
    assert records[SECOND]["status"] == "active"


async def test_an_older_memory_never_hides_what_the_user_just_said(tmp_path):
    # The model picks the older memory (listed second) as the current one.
    model = Model(_verdict("conflict", 1))
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        assert not (await _retain(session, FIRST, "user_turn")).isError
        assert not (await _retain(session, SECOND, "user_turn")).isError

    assert len(model.requests) == 1
    records = _records(tmp_path)
    assert records[FIRST]["status"] == "active"
    assert records[SECOND]["status"] == "active"


async def test_the_user_can_supersede_what_a_page_said(tmp_path):
    model = Model(_verdict("conflict", 0))
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        assert not (await _retain(session, FIRST, "inferred")).isError
        assert not (await _retain(session, SECOND, "user_turn")).isError

    records = _records(tmp_path)
    assert records[SECOND]["status"] == "active"
    assert records[FIRST]["status"] == "superseded"


@pytest.mark.parametrize(
    "case", ["refused", "invalid answer", "mixed", "longer name", "partial name", "no answer", "ordinary"]
)
async def test_retain_with_an_unanswered_link_question(tmp_path, monkeypatch, case):
    """Use the same sampling error Stop sends, or fail to parse a model reply."""
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts]
    )
    name = case == "longer name"
    partial = case == "partial name"
    old = {
        "longer name": "Ann Smith is the user's dentist.",
        "partial name": "Ann plays chess.",
    }.get(case, "The user collects teapots.")
    other = "The user meets their chess partner on Fridays."
    request = "The user asked to forget Ann." if name or partial else "The user asked to forget the teapots."
    extra = "The user keeps bees."
    words = {
        "longer name": "Forget Ann.",
        "partial name": "Forget Ann.",
        "mixed": "Forget the teapots. I keep bees.",
        "ordinary": "I keep bees.",
    }.get(case, "Forget the teapots.")
    facts = [extra] if case == "ordinary" else [request, extra] if case == "mixed" else [request]
    target_question = "SameNameVerdict" if name else "SameThingVerdict"
    questions = []
    offline = True

    async def answer(_, params):
        system = params.systemPrompt or ""
        text = params.messages[-1].content.text
        if _asks_whether_to_keep(system):
            kept = next(([said] for said in (old, other) if said in text), facts)
            return _reply(json.dumps({"keep": True, "facts": kept}))
        if target_question in system and facts[0] in text:
            questions.append(text)
            if offline:
                if case == "invalid answer":
                    return _reply("No verdict.")
                return types.ErrorData(code=-32603, message="Sampling unavailable")
            verdict = {"longer_names": ["Ann Smith"], "same": [1]} if name else {
                "new_is_about": "chess partner" if partial else "teapots",
                "something_else": [], "still_true": [], "changed": [1],
            }
            return _reply(json.dumps(verdict))
        if _asks_what_it_is_news_about(system):
            return _reply(NEWS_ABOUT_NOTHING)
        return _reply(json.dumps({"relationship": "unrelated"}))

    memory = MilaMemMemorySystem(
        config=engine_config(llm="client", embedding=DEFAULT_EMBEDDING), storage_dir=tmp_path
    )
    client_model = ClientModel(timeout_s=5)
    monkeypatch.setattr(model_calls, "_client_completer", client_model.complete)
    server = build_server(memory, AgentMapStore(tmp_path), client_model)
    async with create_connected_server_and_client_session(server, sampling_callback=answer) as session:
        old_meta = _provenance() | {"at": "2026-12-01T10:00:00Z"}
        saved = await session.call_tool("retain", {"content": old}, meta={"skink/provenance": old_meta})
        assert saved.structuredContent == {"stored": True}
        if partial:
            other_meta = old_meta | {"at": "2026-12-01T10:00:30Z"}
            saved = await session.call_tool("retain", {"content": other}, meta={"skink/provenance": other_meta})
            assert saved.structuredContent == {"stored": True}
        meta = {
            "skink/provenance": old_meta | {"at": "2026-12-01T10:01:00Z"},
            "skink/turn_id": "1" * 32,
        }

        async def send(*, late=False):
            result = await session.call_tool("retain", {"content": words, "late": late}, meta=meta)
            assert not result.isError
            return result.structuredContent

        def marked():
            return {r.content for r in memory._load_canonical_store().records if forgotten.is_marked(r)}

        first = await send()
        assert len(questions) == 1 and old in questions[0]
        if partial:
            assert other in questions[0]
        assert marked() == ({old} if partial else set())
        retryable = {"stored": False, "reason": "Not judged yet: no model answered. Whoever it names is forgotten.", "forgot": True}
        if case == "ordinary":
            assert first == await send(late=True) == {"stored": True}
            assert len(questions) == 1
            return
        assert first == retryable
        if case == "no answer":
            # Each retry is a new client call. Every call finishes after one
            # refused question; the service doesn't retry sampling by itself.
            assert await send(late=True) == retryable
            assert await send(late=True) == retryable
            assert len(questions) == 3
            assert not marked()
        else:
            offline = False
            assert await send(late=True) == {"stored": True}
            assert await send(late=True) == {"stored": True}
            assert len(questions) == 2 and (other if partial else old) in questions[1]
            assert marked() == ({old, other} if partial else {old})

    kept = [record.content for record in memory._load_canonical_store().records if record.status == "active"]
    assert kept.count(request) == 1
    if case == "mixed":
        assert kept.count(extra) == 1


class RawClient:
    """JSON-RPC over the server's stdio, by hand. MCP's Python client runs a
    sampling callback inside its receive loop, so it can't read a recall's
    answer while it holds a sampling request; the app's client can."""

    def __init__(self, process):
        self.process = process
        self.buffer = b""
        self.next_id = 0

    async def send(self, message: dict) -> None:
        await self.process.stdin.send((json.dumps(message) + "\n").encode())

    async def request(self, method: str, params: dict) -> int:
        self.next_id += 1
        await self.send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        return self.next_id

    async def receive(self) -> dict:
        while b"\n" not in self.buffer:
            self.buffer += await self.process.stdout.receive()
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    async def until(self, match) -> dict:
        while True:
            message = await self.receive()
            if message.get("method") == "sampling/createMessage":
                system_prompt = message["params"].get("systemPrompt")
                if _asks_whether_to_keep(system_prompt):
                    await self.answer(message["id"], KEEP)
                    continue
                if _asks_what_it_is_news_about(system_prompt):
                    await self.answer(message["id"], NEWS_ABOUT_NOTHING)
                    continue
            if match(message):
                return message

    async def answer(self, request_id, text: str) -> None:
        await self.send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "role": "assistant",
                    "content": {"type": "text", "text": text},
                    "model": "client-model",
                },
            }
        )


@pytest.mark.parametrize("queue_clear", [False, True])
async def test_recall_answers_while_a_retain_waits_on_the_model(tmp_path, queue_clear):
    import os

    from conftest import HF_CACHE_DIR, SERVER_COMMAND

    command = [SERVER_COMMAND, "--backend", "milamem", "--storage", str(tmp_path), "--llm", "client"]
    env = {**os.environ, "HF_HOME": str(HF_CACHE_DIR), "SENTENCE_TRANSFORMERS_HOME": str(HF_CACHE_DIR)}
    async with await anyio.open_process(command, env=env) as process:
        client = RawClient(process)
        with anyio.fail_after(120):
            init = await client.request(
                "initialize",
                {
                    "protocolVersion": types.LATEST_PROTOCOL_VERSION,
                    "capabilities": {"sampling": {}},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            )
            await client.until(lambda m: m.get("id") == init)
            await client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

            meta = {"skink/provenance": _provenance()}
            first = await client.request("tools/call", {"name": "retain", "arguments": {"content": FIRST}, "_meta": meta})
            await client.until(lambda m: m.get("id") == first)
            second = await client.request("tools/call", {"name": "retain", "arguments": {"content": SECOND}, "_meta": meta})
            sampling = await client.until(lambda m: m.get("method") == "sampling/createMessage")

            if queue_clear:
                await client.request("tools/call", {"name": "memory_clear_browsing", "arguments": {}})
            started = time.monotonic()
            recall = await client.request("tools/call", {"name": "recall", "arguments": {"query": "favourite colour"}})
            with anyio.fail_after(8):
                answer = await client.until(lambda m: m.get("id") == recall)
            elapsed = time.monotonic() - started

            await client.send(
                {
                    "jsonrpc": "2.0",
                    "id": sampling["id"],
                    "result": {
                        "role": "assistant",
                        "content": {"type": "text", "text": json.dumps({"relationship": "unrelated"})},
                        "model": "client-model",
                    },
                }
            )
            await client.until(lambda m: m.get("id") == second)
        process.terminate()

    assert "error" not in answer and not answer["result"].get("isError")
    assert FIRST in json.dumps(answer["result"])
    assert elapsed < 2.5


async def test_a_retain_the_client_gives_up_on_is_still_stored(tmp_path):
    """A retain queued behind one waiting on the model can outlast the client's
    patience; the client then cancels it, and it must be stored anyway."""
    import os

    from conftest import HF_CACHE_DIR, SERVER_COMMAND

    third = "I'm vegetarian and I love cooking for friends."
    command = [SERVER_COMMAND, "--backend", "milamem", "--storage", str(tmp_path), "--llm", "client"]
    env = {**os.environ, "HF_HOME": str(HF_CACHE_DIR), "SENTENCE_TRANSFORMERS_HOME": str(HF_CACHE_DIR)}
    async with await anyio.open_process(command, env=env) as process:
        client = RawClient(process)
        with anyio.fail_after(120):
            init = await client.request(
                "initialize",
                {
                    "protocolVersion": types.LATEST_PROTOCOL_VERSION,
                    "capabilities": {"sampling": {}},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            )
            await client.until(lambda m: m.get("id") == init)
            await client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

            meta = {"skink/provenance": _provenance()}
            first = await client.request("tools/call", {"name": "retain", "arguments": {"content": FIRST}, "_meta": meta})
            await client.until(lambda m: m.get("id") == first)
            second = await client.request("tools/call", {"name": "retain", "arguments": {"content": SECOND}, "_meta": meta})
            sampling = await client.until(lambda m: m.get("method") == "sampling/createMessage")
            queued = await client.request("tools/call", {"name": "retain", "arguments": {"content": third}, "_meta": meta})
            await anyio.sleep(0.5)
            await client.send(
                {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": queued, "reason": "timed out"}}
            )
            await anyio.sleep(0.5)
            await client.send(
                {
                    "jsonrpc": "2.0",
                    "id": sampling["id"],
                    "result": {
                        "role": "assistant",
                        "content": {"type": "text", "text": json.dumps({"relationship": "unrelated"})},
                        "model": "client-model",
                    },
                }
            )
            await client.until(lambda m: m.get("id") == second)
            # The app still answers what the server asks about the queued one.
            async with anyio.create_task_group() as asking:
                asking.start_soon(client.until, lambda m: False)
                while third not in _records(tmp_path):
                    await anyio.sleep(0.2)
                asking.cancel_scope.cancel()
            # The server must outlive the cancelled request, and still answer.
            recall = await client.request("tools/call", {"name": "recall", "arguments": {"query": "What do I eat?"}})
            answer = await client.until(lambda m: m.get("id") == recall)
        process.terminate()

    assert _records(tmp_path)[third]["status"] == "active"
    assert "result" in answer


def test_the_omp_surface_refuses_a_client_model(tmp_path):
    import subprocess

    from conftest import SERVER_COMMAND

    result = subprocess.run(
        [SERVER_COMMAND, "--backend", "milamem", "--surface", "omp", "--storage", str(tmp_path), "--llm", "client"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2
    assert "--llm client" in result.stderr
