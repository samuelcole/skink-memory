from __future__ import annotations

from datetime import datetime, timezone

import pytest

from conftest import mcp_client

BACKENDS = ["milamem"]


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
@pytest.mark.parametrize("source", ["observed", "inferred"])
async def test_retain_accepts_observed_and_inferred_sources(tmp_path, backend, source):
    """SKK-57: the app-set sources for what Skink learned from the user's own
    browsing. Still app-set only: there is no path from the agent's
    recall-only endpoint to retain, so a model can never claim either."""
    provenance = _provenance(source=source, site="https://example.com")
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        stored = await session.call_tool(
            "retain",
            {"content": f"a {source} fact"},
            meta={"skink/provenance": provenance},
        )
        assert stored.structuredContent == {"stored": True}

        recalled = await session.call_tool("recall", {"query": f"{source} fact"})
        memories = recalled.structuredContent["memories"]
        assert len(memories) == 1
        assert memories[0]["content"] == f"a {source} fact"
        assert memories[0]["provenance"] == provenance


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("source", ["observed", "inferred"])
@pytest.mark.parametrize(
    "bad_site",
    [None, "example.com", "https://example.com/path", "https://example.com?x=1", "https://"],
)
async def test_retain_refuses_observed_or_inferred_without_a_bare_origin_site(
    tmp_path, backend, source, bad_site
):
    """SKK-57 fix: site must be a bare http(s) origin for observed/inferred,
    so the server never stores a path, query or missing site for either."""
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        result = await session.call_tool(
            "retain",
            {"content": f"a {source} fact"},
            meta={"skink/provenance": _provenance(source=source, site=bad_site)},
        )
        assert result.isError

        recalled = await session.call_tool("recall", {"query": f"{source} fact"})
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
        too_long = await session.call_tool("retain", {"content": "PIN: 9031" + "x" * 4000})
        assert too_long.isError
        assert "9031" not in too_long.model_dump_json()
        assert too_long.content[0].text == "Invalid tool arguments."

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
        too_long_query = await session.call_tool("recall", {"query": "PIN: 9031" + "x" * 1000})
        assert too_long_query.isError
        assert "9031" not in too_long_query.model_dump_json()
        assert too_long_query.content[0].text == "Invalid tool arguments."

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


def _conversation(**overrides):
    base = {"id": "conv-2026-12-04-fred", "title": "Call with Fred", "lines": [3, 7]}
    base.update(overrides)
    return base


@pytest.mark.parametrize("backend", BACKENDS)
async def test_retain_accepts_a_conversation_observation_with_its_source(tmp_path, backend):
    """SKK-165: what Skink heard in a conversation the user let it observe.
    App-set only, like observed and inferred, and recalled with the
    conversation and line span it came from, so the agent can cite it."""
    provenance = _provenance(source="conversation", conversation=_conversation())
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        stored = await session.call_tool(
            "retain",
            {"content": "Fred: the grant deadline moved to January 15."},
            meta={"skink/provenance": provenance},
        )
        assert stored.structuredContent == {"stored": True}

        recalled = await session.call_tool("recall", {"query": "grant deadline"})
        memories = recalled.structuredContent["memories"]
        assert len(memories) == 1
        assert memories[0]["provenance"] == provenance


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "bad_conversation",
    [
        None,
        "conv-1",
        {"title": "no id", "lines": [1, 2]},
        {"id": "", "title": "empty id", "lines": [1, 2]},
        {"id": "conv-1", "title": "no lines"},
        {"id": "conv-1", "title": "backwards", "lines": [5, 2]},
        {"id": "conv-1", "title": "not ints", "lines": ["1", "2"]},
        {"id": "conv-1", "title": "bools", "lines": [True, True]},
    ],
)
async def test_retain_refuses_a_conversation_observation_without_a_conversation_reference(
    tmp_path, backend, bad_conversation
):
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        result = await session.call_tool(
            "retain",
            {"content": "an unattributed conversation fact"},
            meta={
                "skink/provenance": _provenance(
                    source="conversation", conversation=bad_conversation
                )
            },
        )
        assert result.isError

        recalled = await session.call_tool("recall", {"query": "unattributed"})
        assert recalled.structuredContent["memories"] == []


@pytest.mark.parametrize("backend", BACKENDS)
async def test_retain_refuses_a_conversation_observation_with_a_site(tmp_path, backend):
    """A conversation isn't a web page: its provenance names the conversation,
    and site stays null (CONTRACT.md)."""
    provenance = _provenance(
        source="conversation", site="https://example.com", conversation=_conversation()
    )
    async with mcp_client(backend=backend, storage=tmp_path) as session:
        result = await session.call_tool(
            "retain", {"content": "a conversation fact with a site"}, meta={"skink/provenance": provenance}
        )
        assert result.isError
