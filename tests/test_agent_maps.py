from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from conftest import mcp_client

SHOP = "https://shop.example"
LIST_TOOLS = {"memory_list", "memory_edit", "memory_forget", "memory_restore", "memory_clear_browsing"}
MAP_TOOLS = {"map_get", "map_put", "map_delete", "map_list", "site_tool_get", "site_tool_put", "site_tool_delete"}


def _provenance(**overrides):
    base = {
        "source": "app_learned",
        "chat_id": "chat-1",
        "at": datetime.now(timezone.utc).isoformat(),
    }
    base.update(overrides)
    return base


def _map(title="Events"):
    return {"version": 1, "sections": [{"id": "events", "title": title, "url": "/events"}], "workflows": []}


async def _put(session, body, origin=SHOP, **provenance):
    return await session.call_tool(
        "map_put",
        {"origin": origin, "body": body},
        meta={"skink/provenance": _provenance(**provenance)},
    )


async def test_the_server_lists_the_map_tools_beside_the_memory_tools(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        tools = {tool.name: tool for tool in (await session.list_tools()).tools}
        assert MAP_TOOLS | LIST_TOOLS | {"retain", "recall", "delete", "consolidate", "memory_seen"} == set(tools)
        for name in MAP_TOOLS | LIST_TOOLS:
            assert tools[name].inputSchema.get("additionalProperties") is False


async def test_a_map_round_trips_with_its_site_and_provenance(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        stored = await _put(session, _map(), chat_id="chat-7")
        assert stored.structuredContent == {"stored": True}

        got = (await session.call_tool("map_get", {"origin": SHOP})).structuredContent["map"]
        assert got["origin"] == SHOP
        assert got["body"] == _map()
        assert got["provenance"]["source"] == "app_learned"
        assert got["provenance"]["chat_id"] == "chat-7"
        assert got["supersedes"] is None

        listed = (await session.call_tool("map_list", {})).structuredContent["maps"]
        assert [m["origin"] for m in listed] == [SHOP]
        assert listed[0]["identifier"] == got["identifier"]

    assert len(list((tmp_path / "agent-maps").glob("*.json"))) == 1


async def test_relearning_a_site_is_a_revision_of_the_same_record(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _put(session, _map("Events"))
        first = (await session.call_tool("map_get", {"origin": SHOP})).structuredContent["map"]

        unchanged = await _put(session, _map("Events"))
        assert unchanged.structuredContent == {"stored": False}

        await _put(session, _map("What's on"), source="agent_saved")
        second = (await session.call_tool("map_get", {"origin": SHOP})).structuredContent["map"]
        assert second["identifier"] == first["identifier"]
        assert second["revision"] != first["revision"]
        assert second["supersedes"] == first["revision"]
        assert second["body"]["sections"][0]["title"] == "What's on"
        assert second["provenance"]["source"] == "agent_saved"

    record = json.loads(next((tmp_path / "agent-maps").glob("*.json")).read_text())
    assert len(record["revisions"]) == 2


async def test_the_users_own_edit_is_kept_as_a_revision_marked_as_theirs(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _put(session, _map("Events"))
        await _put(session, _map("Talks and readings"), source="user_edited")
        current = (await session.call_tool("map_get", {"origin": SHOP})).structuredContent["map"]
        assert current["provenance"]["source"] == "user_edited"
        assert current["body"]["sections"][0]["title"] == "Talks and readings"

    record = json.loads(next((tmp_path / "agent-maps").glob("*.json")).read_text())
    assert len(record["revisions"]) == 2


async def test_a_site_keeps_its_last_twenty_revisions(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        for i in range(25):
            await _put(session, _map(f"Events {i}"))
    record = json.loads(next((tmp_path / "agent-maps").glob("*.json")).read_text())
    assert len(record["revisions"]) == 20
    assert record["revisions"][-1]["body"]["sections"][0]["title"] == "Events 24"


async def test_deleting_a_map_hides_it_but_keeps_what_it_was(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _put(session, _map())
        deleted = await session.call_tool("map_delete", {"origin": SHOP})
        assert deleted.structuredContent == {"deleted": True}
        assert (await session.call_tool("map_get", {"origin": SHOP})).structuredContent["map"] is None
        assert (await session.call_tool("map_list", {})).structuredContent["maps"] == []

        again = await session.call_tool("map_delete", {"origin": SHOP})
        assert again.structuredContent == {"deleted": False}

        await _put(session, _map("Back"))
        back = (await session.call_tool("map_get", {"origin": SHOP})).structuredContent["map"]
        assert back["body"]["sections"][0]["title"] == "Back"

    record = json.loads(next((tmp_path / "agent-maps").glob("*.json")).read_text())
    assert record["revisions"][0]["valid_until"] is not None
    assert record["revisions"][1]["valid_until"] is None


@pytest.mark.parametrize(
    "provenance",
    [None, {"source": "import", "chat_id": "import", "at": "2026-12-06T00:00:00Z"}, {"source": "page"}],
)
async def test_a_map_without_app_provenance_is_refused(tmp_path, provenance):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        meta = {"skink/provenance": provenance} if provenance is not None else None
        result = await session.call_tool("map_put", {"origin": SHOP, "body": _map()}, meta=meta)
        assert result.isError
        assert (await session.call_tool("map_get", {"origin": SHOP})).structuredContent["map"] is None


@pytest.mark.parametrize(
    "origin", ["https://shop.example/events", "file:///etc", "shop.example", "https://shop.example/"]
)
async def test_a_map_is_keyed_by_a_bare_web_origin(tmp_path, origin):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        assert (await _put(session, _map(), origin=origin)).isError


async def test_an_oversized_map_is_refused(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        body = {"version": 1, "sections": [{"id": "x", "title": "x" * 70000}], "workflows": []}
        assert (await _put(session, body)).isError


async def test_a_map_never_appears_in_recall(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _put(session, _map("Poetry night at the lantern bookshop"))
        recalled = await session.call_tool("recall", {"query": "poetry night lantern bookshop"})
        assert recalled.structuredContent["memories"] == []
