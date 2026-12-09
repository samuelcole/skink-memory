"""The agent's own site tools: each tool's code and input schema is its own
record, beside the site's map, with revisions like a map's."""

from __future__ import annotations

import pytest

from conftest import mcp_client
from skink_memory.agent_maps import AgentMapStore, SiteToolStore
from skink_memory.omp_exchange import export_bundle, import_bundle
from skink_memory.provenance import PROVENANCE_META_KEY

EMBEDDING = "st:all-MiniLM-L6-v2"
SHOP = "https://shop.example"
NEWS = "https://news.example"
META = {PROVENANCE_META_KEY: {"source": "agent_saved", "chat_id": "chat-1", "at": "2026-12-09T10:00:00+00:00"}}


def _tool(code: str = "return 1;") -> dict:
    return {"code": code, "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}}


async def _put(session, name="search_catalog", body=None, origin=SHOP):
    return await session.call_tool(
        "site_tool_put", {"origin": origin, "name": name, "body": body or _tool()}, meta=META
    )


async def test_a_tool_round_trips_by_site_and_name_and_keeps_its_revisions(tmp_path):
    async with mcp_client(backend="example", storage=tmp_path) as session:
        assert not (await _put(session)).isError
        await _put(session, body=_tool("return 2;"))
        await _put(session, name="find_orders")
        got = (await session.call_tool("site_tool_get", {"origin": SHOP, "name": "search_catalog"})).structuredContent["tool"]
        assert got["body"]["code"] == "return 2;"
        assert got["supersedes"] is not None
        assert (await session.call_tool("site_tool_get", {"origin": NEWS, "name": "search_catalog"})).structuredContent["tool"] is None

        assert (await session.call_tool("site_tool_delete", {"origin": SHOP, "name": "search_catalog"})).structuredContent["deleted"]
        assert (await session.call_tool("site_tool_get", {"origin": SHOP, "name": "search_catalog"})).structuredContent["tool"] is None
        record = SiteToolStore(tmp_path).record(SHOP, "search_catalog")
        assert [r["body"]["code"] for r in record["revisions"]] == ["return 1;", "return 2;"]
        assert record["revisions"][-1]["valid_until"] is not None
    assert AgentMapStore(tmp_path).list() == []


@pytest.mark.parametrize("name", ["", "Search", "has space", "x" * 49, "../etc"])
async def test_a_tool_name_is_a_plain_identifier(tmp_path, name):
    async with mcp_client(backend="example", storage=tmp_path) as session:
        assert (await _put(session, name=name)).isError


async def test_an_oversized_tool_and_one_without_provenance_are_refused(tmp_path):
    async with mcp_client(backend="example", storage=tmp_path) as session:
        assert (await _put(session, body=_tool("x" * 20_000))).isError
        bare = await session.call_tool("site_tool_put", {"origin": SHOP, "name": "t", "body": _tool()})
        assert bare.isError


def _indexed(store_dir, *tools):
    entries = [{"name": name, "description": f"{name} on the shop"} for name in tools]
    body = {"version": 1, "sections": [], "workflows": [], "x-skink": {"tools": entries}}
    AgentMapStore(store_dir).put(SHOP, body, META[PROVENANCE_META_KEY])


def test_restoring_a_backup_brings_its_tools_back(tmp_path):
    source, restored = tmp_path / "a", tmp_path / "b"
    SiteToolStore(source).put(SHOP, _tool("return 2;"), META[PROVENANCE_META_KEY], name="search_catalog")
    _indexed(source, "search_catalog")

    import_bundle(export_bundle(source), restored, embedding=EMBEDDING)
    assert SiteToolStore(restored).get(SHOP, "search_catalog")["body"]["code"] == "return 2;"
    assert AgentMapStore(restored).get(SHOP)["body"]["x-skink"]["tools"][0]["name"] == "search_catalog"


def test_importing_into_a_store_with_its_own_maps_merges_the_tools_in(tmp_path):
    source, into = tmp_path / "a", tmp_path / "b"
    provenance = META[PROVENANCE_META_KEY]
    for name, code in (("search_catalog", "return 2;"), ("find_orders", "return 3;")):
        SiteToolStore(source).put(SHOP, _tool(code), provenance, name=name)
    _indexed(source, "search_catalog", "find_orders")

    mine = {
        "version": 1,
        "sections": [{"id": "events", "title": "Events"}],
        "workflows": [],
        "x-skink": {"tools": [{"name": "find_orders", "description": "my own"}]},
    }
    AgentMapStore(into).put(SHOP, mine, provenance)
    SiteToolStore(into).put(SHOP, _tool("return 'mine';"), provenance, name="find_orders")
    AgentMapStore(into).put(NEWS, {"version": 1, "sections": [], "workflows": []}, provenance)

    receipt = import_bundle(export_bundle(source), into, embedding=EMBEDDING)

    assert SiteToolStore(into).get(SHOP, "search_catalog")["body"]["code"] == "return 2;"
    assert SiteToolStore(into).get(SHOP, "find_orders")["body"]["code"] == "return 'mine';"
    shop = AgentMapStore(into).get(SHOP)["body"]
    assert shop["sections"] == mine["sections"]
    assert shop["x-skink"]["tools"] == [
        {"name": "find_orders", "description": "my own"},
        {"name": "search_catalog", "description": "search_catalog on the shop"},
    ]
    outcomes = {e["tool"]: e["outcome"] for e in receipt if e.get("kind") == "site_tool"}
    assert outcomes == {"search_catalog": "accepted", "find_orders": "conflict"}


def test_a_merged_tool_needs_its_listing_from_the_same_bundle(tmp_path):
    source, into = tmp_path / "a", tmp_path / "b"
    SiteToolStore(source).put(SHOP, _tool(), META[PROVENANCE_META_KEY], name="search_catalog")
    AgentMapStore(into).put(NEWS, {"version": 1, "sections": [], "workflows": []}, META[PROVENANCE_META_KEY])

    receipt = import_bundle(export_bundle(source), into, embedding=EMBEDDING)

    assert SiteToolStore(into).get(SHOP, "search_catalog") is None
    [entry] = [e for e in receipt if e.get("kind") == "site_tool"]
    assert entry["outcome"] == "rejected"
    assert "lists" in entry["reason"]
