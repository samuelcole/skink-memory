"""A partially saved request to forget can be retried without duplicating facts."""

import json

import mcp.types as types
from mcp.shared.memory import create_connected_server_and_client_session

from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import DEFAULT_EMBEDDING, engine_config
from skink_memory.engine import forgotten, model_calls, recall_strategies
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
