from __future__ import annotations

from datetime import datetime, timezone

import pytest

from conftest import mcp_client

BACKENDS = ["milamem", "example"]


def _provenance(**overrides):
    base = {
        "source": "user_turn",
        "chat_id": "chat-1",
        "at": datetime.now(timezone.utc).isoformat(),
        "site": None,
        "fragment": None,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("backend", BACKENDS)
async def test_tools_list_has_the_four_memory_tools(tmp_path, backend):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        tools = await session.list_tools()
        names = {tool.name for tool in tools.tools}
        assert {"retain", "recall", "delete", "consolidate"} <= names
        for tool in tools.tools:
            assert tool.inputSchema.get("additionalProperties") is False


@pytest.mark.parametrize("backend", BACKENDS)
async def test_retain_without_provenance_is_refused(tmp_path, backend):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        result = await session.call_tool("retain", {"content": "unreachable fact"})
        assert result.isError

        recalled = await session.call_tool("recall", {"query": "unreachable"})
        assert recalled.structuredContent["memories"] == []


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad_source", ["page", "import"])
async def test_retain_refuses_non_user_turn_source_over_mcp(tmp_path, backend, bad_source):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        result = await session.call_tool(
            "retain",
            {"content": "a page-sourced fact"},
            meta={"skink/provenance": _provenance(source=bad_source)},
        )
        assert result.isError

        recalled = await session.call_tool("recall", {"query": "page-sourced"})
        assert recalled.structuredContent["memories"] == []


@pytest.mark.parametrize("backend", BACKENDS)
async def test_retain_then_recall_roundtrips_content_and_provenance(tmp_path, backend):
    provenance = _provenance(chat_id="chat-roundtrip")
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        stored = await session.call_tool(
            "retain",
            {"content": "the user's favorite color is teal"},
            meta={"skink/provenance": provenance},
        )
        assert stored.structuredContent == {"stored": True}

        recalled = await session.call_tool("recall", {"query": "favorite color"})
        memories = recalled.structuredContent["memories"]
        assert len(memories) == 1
        assert memories[0]["content"] == "the user's favorite color is teal"
        assert memories[0]["provenance"] == provenance


@pytest.mark.parametrize("backend", BACKENDS)
async def test_retain_content_limits(tmp_path, backend):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        too_long = await session.call_tool("retain", {"content": "x" * 4001})
        assert too_long.isError

        empty = await session.call_tool("retain", {"content": ""})
        assert empty.isError

        with_extra_field = await session.call_tool(
            "retain", {"content": "ok", "extra": "nope"}
        )
        assert with_extra_field.isError

        at_the_boundary = await session.call_tool(
            "retain", {"content": "y" * 4000}, meta={"skink/provenance": _provenance()}
        )
        assert at_the_boundary.structuredContent == {"stored": True}


@pytest.mark.parametrize("backend", BACKENDS)
async def test_recall_query_and_top_k_limits(tmp_path, backend):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        too_long_query = await session.call_tool("recall", {"query": "x" * 1001})
        assert too_long_query.isError

        bad_top_k = await session.call_tool("recall", {"query": "x", "top_k": 11})
        assert bad_top_k.isError

        zero_top_k = await session.call_tool("recall", {"query": "x", "top_k": 0})
        assert zero_top_k.isError


@pytest.mark.parametrize("backend", BACKENDS)
async def test_delete_query_limits(tmp_path, backend):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        too_long = await session.call_tool("delete", {"query": "x" * 1001})
        assert too_long.isError

        empty = await session.call_tool("delete", {"query": ""})
        assert empty.isError


@pytest.mark.parametrize("backend", BACKENDS)
async def test_errors_have_no_traceback(tmp_path, backend):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        result = await session.call_tool("retain", {"content": "no provenance"})
        assert result.isError
        text = result.content[0].text
        assert "Traceback" not in text
        assert len(text) < 200
