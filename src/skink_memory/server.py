"""The stdio MCP server: four tools over one HEAMS memory system."""

from __future__ import annotations

import json
from typing import Any

import mcp.server.lowlevel
import mcp.server.stdio
import mcp.types as types
from heams.memory_systems.api import BaseMemorySystem

from skink_memory.agent_maps import MAX_BODY_CHARS, AgentMapStore, valid_origin
from skink_memory.provenance import (
    PROVENANCE_META_KEY,
    validate_map_provenance,
    validate_mcp_provenance,
)

RECALL_TOP_K_DEFAULT = 5

_STRING_LIMITS = {
    "content": (1, 4000),
    "query": (1, 1000),
}


def _bounded_string(field: str) -> dict[str, Any]:
    minimum, maximum = _STRING_LIMITS[field]
    return {"type": "string", "minLength": minimum, "maxLength": maximum}


TOOLS = [
    types.Tool(
        name="retain",
        description="Save a memory, carrying the caller's provenance.",
        inputSchema={
            "type": "object",
            "properties": {"content": _bounded_string("content")},
            "required": ["content"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="recall",
        description="Search stored memories.",
        inputSchema={
            "type": "object",
            "properties": {
                "query": _bounded_string("query"),
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="delete",
        description="Delete memories matching a query.",
        inputSchema={
            "type": "object",
            "properties": {"query": _bounded_string("query")},
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="consolidate",
        description="Run the backend's maintenance pass, if it has one.",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
]

_ORIGIN = {"type": "string", "minLength": 1, "maxLength": 300}


def _map_tool(name: str, description: str, properties: dict[str, Any]) -> types.Tool:
    return types.Tool(
        name=name,
        description=description,
        inputSchema={
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    )


# For the app only: the agent's endpoint offers recall alone (CONTRACT.md).
MAP_TOOLS = [
    _map_tool("map_get", "Get a site's current agent map.", {"origin": _ORIGIN}),
    _map_tool(
        "map_put",
        "Store a site's agent map as its newest revision, carrying the app's provenance.",
        {"origin": _ORIGIN, "body": {"type": "object"}},
    ),
    _map_tool("map_delete", "Mark a site's agent map deleted.", {"origin": _ORIGIN}),
    _map_tool("map_list", "List every site's current agent map.", {}),
]

TOOL_NAMES = tuple(tool.name for tool in TOOLS)


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], isError=True
    )


def _parse_rendered_entry(rendered: str) -> dict[str, Any]:
    """Reverses `render_tool_memory_entry`: with metadata, it's a JSON object
    `{"content", "metadata"}`; without, it's the bare content string."""
    try:
        parsed = json.loads(rendered)
    except (json.JSONDecodeError, ValueError):
        return {"content": rendered, "provenance": None}
    if not isinstance(parsed, dict) or "content" not in parsed:
        return {"content": rendered, "provenance": None}
    metadata = parsed.get("metadata") or {}
    return {"content": parsed["content"], "provenance": metadata.get(PROVENANCE_META_KEY)}


def build_server(memory: BaseMemorySystem, maps: AgentMapStore) -> "mcp.server.lowlevel.Server":
    server = mcp.server.lowlevel.Server("skink-memory")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return TOOLS + MAP_TOOLS

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]):
        if name == "retain":
            return _handle_retain(server, memory, arguments)
        if name == "recall":
            return _handle_recall(memory, arguments)
        if name == "delete":
            return _handle_delete(memory, arguments)
        if name == "consolidate":
            return _handle_consolidate(memory)
        if name.startswith("map_"):
            return _handle_map(server, maps, name, arguments)
        return _error(f"unknown tool {name!r}")

    return server


def _handle_retain(server: "mcp.server.lowlevel.Server", memory: BaseMemorySystem, arguments: dict[str, Any]):
    meta = server.request_context.meta
    provenance = (meta.model_extra or {}).get(PROVENANCE_META_KEY) if meta is not None else None
    reason = validate_mcp_provenance(provenance)
    if reason is not None:
        return _error(reason)

    memory.retain(content=arguments["content"], metadata={PROVENANCE_META_KEY: provenance})
    return {"stored": True}


def _handle_recall(memory: BaseMemorySystem, arguments: dict[str, Any]):
    top_k = arguments.get("top_k", RECALL_TOP_K_DEFAULT)
    rendered = memory.recall(query=arguments["query"], top_k=top_k)
    return {"memories": [_parse_rendered_entry(entry) for entry in rendered]}


def _handle_delete(memory: BaseMemorySystem, arguments: dict[str, Any]):
    return {"result": memory.delete(arguments["query"])}


def _handle_consolidate(memory: BaseMemorySystem):
    return {"result": memory.consolidate()}


def _handle_map(
    server: "mcp.server.lowlevel.Server", maps: AgentMapStore, name: str, arguments: dict[str, Any]
):
    if name == "map_list":
        return {"maps": maps.list()}
    origin = arguments["origin"]
    if not valid_origin(origin):
        return _error("origin must be a bare http(s) origin, such as https://example.com")
    if name == "map_get":
        return {"map": maps.get(origin)}
    if name == "map_delete":
        return {"deleted": maps.delete(origin)}
    if name == "map_put":
        meta = server.request_context.meta
        provenance = (meta.model_extra or {}).get(PROVENANCE_META_KEY) if meta is not None else None
        reason = validate_map_provenance(provenance)
        if reason is not None:
            return _error(reason)
        if len(json.dumps(arguments["body"])) > MAX_BODY_CHARS:
            return _error(f"a map is limited to {MAX_BODY_CHARS} characters of JSON")
        return {"stored": maps.put(origin, arguments["body"], provenance)}
    return _error(f"unknown tool {name!r}")


async def serve_stdio(memory: BaseMemorySystem, maps: AgentMapStore) -> None:
    server = build_server(memory, maps)
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
