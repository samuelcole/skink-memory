"""A partially saved request to forget can be retried without duplicating facts."""

import json

import mcp.types as types
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import DEFAULT_EMBEDDING, engine_config
from skink_memory.engine import forgotten, model_calls, recall_strategies
from skink_memory.engine.keep import CHECKED_META_KEY
from skink_memory.engine.milamem import MilaMemMemorySystem
from skink_memory.sampling import ClientModel
from skink_memory.server import build_server

from test_sampling import NEWS_ABOUT_NOTHING, _ids_in, _provenance, _reply


async def test_unflagged_retry_keeps_one_wording_and_does_not_drop_a_distinct_fact(tmp_path, monkeypatch):
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts]
    )
    old = "The user collects teapots."
    ask = "The user asked to forget the teapots."
    fact = "The user keeps bees."
    reworded = "The user is a beekeeper."
    new_detail = "The user keeps their hives in an orchard."
    words = "Forget the teapots. I keep bees, with my hives in an orchard."
    attempt = 0
    questions = 0

    async def answer(_, params):
        nonlocal questions
        prompt = params.systemPrompt or ""
        text = params.messages[-1].content.text
        if "KeepVerdict" in prompt:
            facts = [old] if old in text else [fact, ask] if attempt == 1 else [reworded, new_detail, ask]
            return _reply(json.dumps({"keep": True, "facts": facts}))
        if "SameThingVerdict" in prompt:
            if ask in text and old in text:
                questions += 1
                if attempt < 3:
                    return types.ErrorData(code=-32603, message="Sampling unavailable")
                return _reply(json.dumps({"new_is_about": "teapots", "something_else": [], "still_true": [], "changed": [1]}))
            return _reply(NEWS_ABOUT_NOTHING)
        if "from the same message" in prompt and reworded in text and fact in text:
            return _reply(json.dumps({"relationship": "duplicate", "canonical_id": _ids_in(params)[1]}))
        return _reply(json.dumps({"relationship": "related"}))

    memory = MilaMemMemorySystem(
        config=engine_config(llm="client", embedding=DEFAULT_EMBEDDING), storage_dir=tmp_path
    )
    client_model = ClientModel(timeout_s=5)
    monkeypatch.setattr(model_calls, "_client_completer", client_model.complete)
    server = build_server(memory, AgentMapStore(tmp_path), client_model)
    first_meta = _provenance() | {"at": "2026-12-01T10:00:00Z"}
    meta = {
        "skink/provenance": first_meta | {"at": "2026-12-01T10:01:00Z"},
        "skink/turn_id": "1" * 32,
    }

    async with create_connected_server_and_client_session(server, sampling_callback=answer) as session:
        saved = await session.call_tool("retain", {"content": old}, meta={"skink/provenance": first_meta})
        assert saved.structuredContent == {"stored": True}
        for attempt in (1, 2, 3):
            saved = await session.call_tool("retain", {"content": words}, meta=meta)
            assert not saved.isError
            active = [r for r in memory._load_canonical_store().records if r.status == "active"]
            assert questions == attempt
            assert {r.content for r in active if forgotten.is_marked(r)} == ({old} if attempt == 3 else set())
            if attempt < 3:
                assert saved.structuredContent["stored"] is False
                assert saved.structuredContent["forgot"] is True
            else:
                assert saved.structuredContent == {"stored": True}
            assert [r.content for r in active if r.content in (fact, reworded)] == [fact]
            assert (new_detail in {r.content for r in active}) == (attempt > 1)


@pytest.mark.parametrize("case", [
    "forget", "conflict", "fuller", "unchecked", "marked", "no answer", "bad ID",
    "older conflict", "older repeat",
])
async def test_retry_comparison(tmp_path, monkeypatch, case):
    old = "The user collects teapots."
    fact, retry = {
        "forget": ("The user resides in Harrow.", "The user lives in Harrow."),
        "conflict": ("The user keeps bees.", "The user does not keep bees."),
        "fuller": ("The user keeps bees.", "The user keeps bees in an orchard."),
    }.get(case, ("The user keeps bees.", "The user is a beekeeper."))
    harrow = "The user lives in Harrow."
    leeds = "The user lives in Leeds."
    resides = "The user resides in Harrow."
    older = case.startswith("older")
    if older:
        retry = leeds if case == "older conflict" else resides
    ask = (
        "The user asked to forget that they live in Harrow."
        if case == "forget" else "The user asked to forget the teapots."
    )
    monkeypatch.setattr(
        recall_strategies, "embed_texts",
        lambda model, texts: [
            [0.0, 0.0, 1.0] if older and t in (harrow, retry) else
            [1.0, 0.0, 0.0] if t in (fact, retry) else [0.8, 0.6, 0.0]
            for t in texts
        ],
    )
    attempt = 0
    extra_ask = "The user asked to forget their cups."
    decisions = []
    questions = []
    shown = []

    async def answer(_, params):
        prompt = params.systemPrompt or ""
        text = params.messages[-1].content.text
        if "KeepVerdict" in prompt:
            facts = [harrow if harrow in text else old] if not attempt else [fact if attempt == 1 else retry, ask]
            if case == "no answer" and attempt == 2:
                facts.append(extra_ask)
            return _reply(json.dumps({"keep": True, "facts": facts}))
        if attempt == 2:
            shown.append(text)
        if "SameThingVerdict" in prompt:
            if text.startswith(f"NEW: {ask}\n"):
                questions.append(attempt)
                if attempt == 1:
                    return types.ErrorData(code=-32603, message="Sampling unavailable")
            if text.startswith(f"NEW: {extra_ask}\n"):
                questions.append("extra")
            return _reply(NEWS_ABOUT_NOTHING)
        if attempt == 2 and older and retry in text and harrow in text:
            decisions.append(text)
            new_id, old_id = _ids_in(params)[:2]
            return _reply(json.dumps({
                "relationship": "conflict" if case == "older conflict" else "duplicate",
                "canonical_id": new_id if case == "older conflict" else old_id,
            }))
        if attempt == 2 and fact in text and retry in text:
            decisions.append(text)
            if older:
                return _reply(json.dumps({"relationship": "related"}))
            new_id, saved_id = _ids_in(params)[:2]
            if case == "no answer":
                return types.ErrorData(code=-32603, message="Sampling unavailable")
            if case == "bad ID":
                return _reply(json.dumps({"relationship": "duplicate", "canonical_id": "unlisted"}))
            return _reply(json.dumps({
                "relationship": "conflict" if case == "conflict" else "duplicate",
                "canonical_id": new_id if case in ("conflict", "fuller") else saved_id,
            }))
        return _reply(json.dumps({"relationship": "related"}))

    memory = MilaMemMemorySystem(
        config=engine_config(llm="client", embedding=DEFAULT_EMBEDDING), storage_dir=tmp_path
    )
    client_model = ClientModel(timeout_s=5)
    monkeypatch.setattr(model_calls, "_client_completer", client_model.complete)
    server = build_server(memory, AgentMapStore(tmp_path), client_model)
    first_meta = _provenance() | {"at": "2026-12-01T10:00:00Z"}
    meta = {
        "skink/provenance": first_meta | {"at": "2026-12-01T10:01:00Z"},
        "skink/turn_id": "1" * 32,
    }
    words = "Forget that I live in Harrow." if case == "forget" else "Forget the teapots. Something about bees."

    async with create_connected_server_and_client_session(server, sampling_callback=answer) as session:
        saved = await session.call_tool("retain", {"content": old}, meta={"skink/provenance": first_meta})
        assert saved.structuredContent == {"stored": True}
        if older:
            earlier = await session.call_tool("retain", {"content": harrow}, meta={
                "skink/provenance": first_meta | {"at": "2026-12-01T10:00:30Z"},
            })
            assert earlier.structuredContent == {"stored": True}
        attempt = 1
        first = await session.call_tool("retain", {"content": words}, meta=meta)
        assert first.structuredContent["stored"] is False and first.structuredContent["forgot"] is True
        if case in ("unchecked", "marked"):
            # Seed a private fact without advancing the server's late-write watermark.
            store = memory._load_canonical_store()
            [record] = [r for r in store.records if r.content == fact]
            if case == "unchecked":
                del record.metadata[CHECKED_META_KEY]
            else:
                forgotten.mark(store, {record.id})
            memory._save_canonical_store(store)
        attempt = 2
        second = await session.call_tool(
            "retain", {"content": words, "checked_only": case == "unchecked"}, meta=meta
        )
        assert second.structuredContent == {"stored": True}

    assert questions == ([1, 2, "extra"] if case == "no answer" else [1, 2])
    records = {r.content: r for r in memory._load_canonical_store().records}
    if case in ("unchecked", "marked"):
        assert all(fact not in prompt for prompt in shown)
    elif older:
        assert records[fact].status == "active"
        if case == "older conflict":
            assert records[harrow].status == "superseded" and records[harrow].superseded_by == records[retry].id
        else:
            assert records[retry].status == "superseded" and records[retry].superseded_by == records[harrow].id
        assert len(decisions) == 2
        return
    else:
        assert len(decisions) == 1
    if case == "forget":
        assert forgotten.is_marked(records[fact])
        assert records[ask].metadata[forgotten.MATCHED_FORGET] is True
        assert records[retry].status == "superseded" and records[retry].superseded_by == records[fact].id
    elif case in ("conflict", "fuller"):
        assert records[fact].status == "superseded" and records[fact].superseded_by == records[retry].id
        assert records[retry].status == "active"
    else:
        assert records[fact].status == records[retry].status == "active"
        assert forgotten.is_marked(records[fact]) == (case == "marked")
