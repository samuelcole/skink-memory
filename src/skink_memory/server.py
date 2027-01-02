"""The stdio MCP server: the tools in CONTRACT.md over one HEAMS memory system, or with
`--surface omp` the Open Memory Protocol runtime calls over the same store."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import anyio.lowlevel
import mcp.server.lowlevel
import mcp.server.stdio
import mcp.types as types
from skink_memory.engine.ai_history import AI_META_KEY, ASKING, Asking, history_in, valid_ai
from skink_memory.engine.heams_api.api import BaseMemorySystem
from skink_memory.engine.forgotten import FORGOTTEN_META_KEY, MATCHED_FORGET
from skink_memory.engine.design.retain.lifecycle import (
    NOT_JUDGED,
    NOT_JUDGED_BUT_FORGOT,
    SAYS_NOTHING,
    TOO_LATE,
)
from skink_memory.engine.heams_api.base import FAILED_TO_RETAIN, StoreUnreadable
from skink_memory.engine.keep import (
    BROWSING_META_KEY,
    VISITS_META_KEY,
    RECALL_BROWSING,
    CHECKED_META_KEY,
    CHECKED_ONLY,
    ID_META_KEY,
    WITH_IDS,
    LATE,
    DERIVED_FROM_META_KEY,
    KeepJudgeConfig,
    tells_no_secret,
    typed_by_user,
)
from skink_memory.engine.temporal import said_at

from skink_memory.agent_maps import (
    MAX_BODY_CHARS,
    MAX_TOOL_BODY_CHARS,
    AgentMapStore,
    SiteToolStore,
    valid_origin,
    valid_tool_name,
)
from skink_memory.engine.model_calls import set_client_completer
from skink_memory.memory_list import LIST_LIMIT_DEFAULT, LIST_LIMIT_MAX, MemoryList
from skink_memory.omp_exchange import known_origin, withheld_messages
from skink_memory.omp_runtime import CAPABILITIES, OmpRuntime
from skink_memory.provenance import (
    PROVENANCE_META_KEY,
    validate_map_provenance,
    validate_mcp_provenance,
)
from skink_memory.sampling import ClientModel
from skink_memory.turns import TURN_META_KEY, OtherTask, Turns, valid_turn_id

if TYPE_CHECKING:
    # Imported lazily at run time: backends.py sets the model cache first.
    from skink_memory.engine.milamem import MilaMemMemorySystem

RECALL_TOP_K_DEFAULT = 5

_STRING_LIMITS = {
    "content": (1, 4000),
    "query": (1, 1000),
}


def _bounded_string(field: str) -> dict[str, Any]:
    minimum, maximum = _STRING_LIMITS[field]
    return {"type": "string", "minLength": minimum, "maxLength": maximum}


_CHECKED_ONLY = {
    "type": "boolean",
    "description": "Leave out memories that no model has looked for passwords in. "
    "For every online model.",
}

TOOLS = [
    types.Tool(
        name="retain",
        description="Save a memory, carrying the caller's provenance.",
        _meta={TURN_META_KEY: True},  # a client can only count on IDs if they're known
        inputSchema={
            "type": "object",
            "properties": {
                "content": _bounded_string("content"),
                "checked_only": _CHECKED_ONLY,
                "late": {
                    "type": "boolean",
                    "description": "The user typed or changed something since this message. "
                    "It counts from when it was typed, never against anything newer.",
                },
            },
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
                "with_source": {
                    "type": "boolean",
                    "description": "Also return, with each memory written from a "
                    "message, that message as the user typed it.",
                },
                "checked_only": _CHECKED_ONLY,
                "with_ids": {"type": "boolean", "description": "Also return each memory's ID."},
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
            "properties": {"query": _bounded_string("query"), "checked_only": _CHECKED_ONLY},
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
_TOOL_NAME = {"type": "string", "maxLength": 100}


def _app_tool(
    name: str, description: str, properties: dict[str, Any], *, optional: tuple[str, ...] = ()
) -> types.Tool:
    return types.Tool(
        name=name,
        description=description,
        inputSchema={
            "type": "object",
            "properties": properties,
            "required": [name for name in properties if name not in optional],
            "additionalProperties": False,
        },
    )


# For the app only: the agent's endpoint offers recall alone (CONTRACT.md).
MAP_TOOLS = [
    _app_tool("map_get", "Get a site's current agent map.", {"origin": _ORIGIN}),
    _app_tool(
        "map_put",
        "Store a site's agent map as its newest revision, carrying the app's provenance.",
        {"origin": _ORIGIN, "body": {"type": "object"}},
    ),
    _app_tool("map_delete", "Mark a site's agent map deleted.", {"origin": _ORIGIN}),
    _app_tool("map_list", "List every site's current agent map.", {}),
    _app_tool(
        "site_tool_get",
        "Get the code and input schema of one of the agent's own tools for a site.",
        {"origin": _ORIGIN, "name": _TOOL_NAME},
    ),
    _app_tool(
        "site_tool_put",
        "Store one of the agent's own tools for a site as its newest revision, carrying the app's provenance.",
        {"origin": _ORIGIN, "name": _TOOL_NAME, "body": {"type": "object"}},
    ),
    _app_tool(
        "site_tool_delete",
        "Mark one of the agent's own tools for a site deleted.",
        {"origin": _ORIGIN, "name": _TOOL_NAME},
    ),
]

_MEMORY_ID = {"type": "string", "minLength": 1, "maxLength": 200}

# For the app only, like the map tools: the person's own list of memories.
LIST_TOOLS = [
    _app_tool(
        "memory_list",
        "List current memories, newest first.",
        {
            "query": {"type": "string", "maxLength": 1000},
            "after": _MEMORY_ID,
            "limit": {"type": "integer", "minimum": 1, "maximum": LIST_LIMIT_MAX},
        },
        optional=("query", "after", "limit"),
    ),
    _app_tool(
        "memory_edit",
        "Replace one memory's words, carrying the app's provenance.",
        {"id": _MEMORY_ID, "content": _bounded_string("content"), "checked_only": _CHECKED_ONLY},
        optional=("checked_only",),
    ),
    _app_tool(
        "memory_forget", "Forget one memory with an optional reason.",
        {"id": _MEMORY_ID, "reason": {"type": "string", "maxLength": 300}, "checked_only": _CHECKED_ONLY},
        optional=("reason", "checked_only"),
    ),
    _app_tool("memory_restore", "Take back forgetting one memory.", {"id": _MEMORY_ID}),
    _app_tool(
        "memory_clear_browsing", "Erase browsing memories when the person clears history.",
        {"host": {"type": "string", "minLength": 1, "maxLength": 300}, "under": {"type": "boolean"}},
        optional=("host", "under"),
    ),
]

# For the app only: no AI says what it was shown, or is told.
SEEN_TOOL = _app_tool(
    "memory_seen",
    "Note that the AI in `_meta` is about to be sent these memories, or a chat that used them.",
    {
        "ids": {"type": "array", "items": _MEMORY_ID, "minItems": 1, "maxItems": 1000},
        "kind": {"type": "string", "enum": ["seen", "chat"]},
    },
    optional=("kind",),
)

TOOL_NAMES = tuple(tool.name for tool in TOOLS)


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], isError=True
    )


def _parse_rendered_entry(rendered: str, *, with_source: bool = False) -> dict[str, Any]:
    """Reverses `render_tool_memory_entry`: with metadata, it's a JSON object
    `{"content", "metadata"}`; without, it's the bare content string."""
    try:
        parsed = json.loads(rendered)
    except (json.JSONDecodeError, ValueError):
        return {"content": rendered, "provenance": None}
    if not isinstance(parsed, dict) or "content" not in parsed:
        return {"content": rendered, "provenance": None}
    metadata = parsed.get("metadata") or {}
    entry = {"content": parsed["content"], "provenance": metadata.get(PROVENANCE_META_KEY)}
    if visits := metadata.get(VISITS_META_KEY):
        recent = ", ".join(at[:16].replace("T", " ") for at in visits[-5:])
        entry["content"] += f" Visited on {len(visits)} days. Recent first visits (local): {recent}."
    derived_from = metadata.get(DERIVED_FROM_META_KEY)
    if with_source and isinstance(derived_from, dict) and isinstance(derived_from.get("content"), str):
        entry["source"] = derived_from["content"]
    if FORGOTTEN_META_KEY in metadata:
        entry["forgotten"] = True
    if metadata.get(MATCHED_FORGET) is True:
        entry["matched_forget"] = True
    if CHECKED_META_KEY in metadata:
        entry["checked"] = True
    if ID_META_KEY in metadata:
        entry["id"] = metadata[ID_META_KEY]
    return entry


async def _in_thread(operation):
    """Run an engine call off the event loop.

    The thread can't be interrupted, so a request the client cancels still
    returns or raises here, and the SDK has already answered it. The
    checkpoint raises the cancellation instead, so the SDK drops the request
    rather than answering it twice, which its assertion turns into a crash
    of the whole server.
    """
    try:
        return await anyio.to_thread.run_sync(operation)
    finally:
        await anyio.lowlevel.checkpoint()


def build_server(
    memory: BaseMemorySystem, maps: AgentMapStore, client_model: ClientModel | None = None
) -> "mcp.server.lowlevel.Server":
    server = mcp.server.lowlevel.Server("skink-memory")
    tools = SiteToolStore(maps.dir.parent)
    listed = MemoryList(maps.dir.parent)
    turns = Turns(maps.dir.parent, memory)
    history = history_in(maps.dir.parent)
    # The engine runs off the event loop, so its sampling requests to the client
    # can go out and come back mid-call. Writes take turns; recall doesn't wait
    # for them, since every operation reloads the stores and saves atomically,
    # and a turn's recall must not sit behind a retain waiting on the model.
    writes = anyio.Lock()
    # A recall can write earlier words back into the embedding cache. Drain
    # readers only for history removal, never for an ordinary model-backed save.
    recalls = anyio.Lock()

    # When the person typed or did the newest thing handled so far. The client's
    # times only go up while it runs, and it starts this server.
    newest = float("-inf")

    async def write(operation, *, typed: float | None = None, did: float | None = None, drain_recalls=False):
        # Shielded: a client that gives up on a write still gets it done, so a
        # retain queued behind one waiting on the model isn't lost.
        nonlocal newest
        try:
            with anyio.CancelScope(shield=True):
                async with writes, (recalls if drain_recalls else nullcontext()):
                    # The client can't always know that something newer went
                    # first: it may have given up on that one.
                    if typed is not None and typed < newest:
                        LATE.set(True)
                    try:
                        return await anyio.to_thread.run_sync(lambda: (turns.settle(), operation())[1])
                    finally:
                        newest = max(newest, *(at for at in (typed, did) if at is not None), float("-inf"))
        finally:
            await anyio.lowlevel.checkpoint()  # see _in_thread

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [*TOOLS, *MAP_TOOLS, *LIST_TOOLS, SEEN_TOOL]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]):
        try:
            return await dispatch(name, arguments)
        except StoreUnreadable as error:
            result = _error(str(error))
            result.structuredContent = {"reason": "unreadable"}
            return result

    async def dispatch(name: str, arguments: dict[str, Any]):
        if client_model is not None:
            client_model.bind(server.request_context.session)
        # Each call runs in a copy of this context, so it's set for this one alone.
        meta = server.request_context.meta
        browsing = meta is not None and (meta.model_extra or {}).get(BROWSING_META_KEY) is True
        RECALL_BROWSING.set(name == "recall" and browsing)
        CHECKED_ONLY.set(arguments.get("checked_only") is True)
        LATE.set(arguments.get("late") is True)
        WITH_IDS.set(arguments.get("with_ids") is True)
        ASKING.set(Asking(valid_ai(((meta.model_extra or {}) if meta is not None else {}).get(AI_META_KEY))))
        if name == "retain":
            provenance, reason = _retain_provenance(server)
            if reason is not None:
                return _error(reason)
            metadata = {PROVENANCE_META_KEY: provenance}
            if browsing and provenance["source"] == "observed":
                metadata[BROWSING_META_KEY] = True
                if (meta.model_extra or {}).get("skink/stay") is True:
                    from datetime import datetime

                    at = provenance["at"]
                    try:
                        when = datetime.fromisoformat(at)
                    except ValueError:
                        return _error("Invalid visit time")
                    if when.tzinfo is None or not at.startswith(when.date().isoformat() + "T"):
                        return _error("Visit time needs a local date and offset")
                    metadata[VISITS_META_KEY] = [at]
                    if "skink/frontTitle" in meta.model_extra:
                        title = meta.model_extra["skink/frontTitle"]
                        if not isinstance(title, str) or not 1 <= len(title) <= 120 or title != " ".join(title.split()):
                            return _error("Invalid front-page title")
                        metadata["skink/frontTitle"] = title

            async def saved(operation) -> str:
                try:
                    return await write(
                        operation, typed=said_at(metadata) if typed_by_user(metadata) else None
                    )
                except OSError as error:  # turns.json can't be read
                    return f"{FAILED_TO_RETAIN}{error}"

            def save() -> str:
                return memory.retain(content=arguments["content"], metadata=metadata)

            meta = server.request_context.meta.model_extra or {}
            if TURN_META_KEY in meta:
                turn = meta[TURN_META_KEY]
                if not valid_turn_id(turn):
                    return _error(f"{TURN_META_KEY} must be 32 lowercase hexadecimal digits")
                try:
                    said = await saved(
                        lambda: turns.once(turn, provenance["chat_id"], save, final=lambda said: said == TOO_LATE)
                    )
                except OtherTask:
                    return _error(f"{TURN_META_KEY} belongs to a message in another task")
            else:
                said = await saved(save)
            # The client may ask again, once its model can answer.
            if said == NOT_JUDGED:
                return {"stored": False, "reason": NOT_JUDGED}
            if said == NOT_JUDGED_BUT_FORGOT:
                return {"stored": False, "reason": said, "forgot": True}
            if said == SAYS_NOTHING:
                return {"stored": True, "kept": False}
            if said == TOO_LATE:
                return {"stored": False, "reason": TOO_LATE}
            if said.startswith(FAILED_TO_RETAIN):
                return {"stored": False, "reason": "The memory couldn't be saved."}
            return {"stored": True}
        if name == "recall":
            async with recalls:
                return await _in_thread(lambda: _handle_recall(memory, arguments))
        if name == "memory_seen":
            # Like recall, it never waits for a save: a chat is waiting for it.
            asking, kind = ASKING.get(), arguments.get("kind", "seen")
            return {"noted": await _in_thread(lambda: history.note(arguments["ids"], kind, asking.ai))}
        if name == "delete":
            return {"result": await write(lambda: memory.delete(arguments["query"]), did=time.time())}
        if name == "consolidate":
            return {"result": await write(memory.consolidate)}
        if name == "memory_list":
            return await _in_thread(
                lambda: listed.list(
                    query=arguments.get("query", ""),
                    after=arguments.get("after"),
                    limit=arguments.get("limit", LIST_LIMIT_DEFAULT),
                )
            )
        if name == "memory_edit":
            provenance, reason = _retain_provenance(server)
            if reason is None and provenance["source"] != "user_turn":
                reason = "memory_edit requires provenance source user_turn"
            content = arguments["content"].strip()
            if reason is None and not content:
                reason = "a memory needs some words"
            if reason is not None:
                return _error(reason)
            judge = getattr(memory.config, "keep_judge", KeepJudgeConfig())
            return await write(
                lambda: listed.edit(
                    arguments["id"], content, provenance, lambda words: tells_no_secret(words, judge)
                ),
                did=said_at({PROVENANCE_META_KEY: provenance}),
            )
        if name == "memory_clear_browsing":
            if "under" in arguments and "host" not in arguments:
                return _error("A domain is required for under.")
            return await write(
                lambda: listed.clear_browsing(
                    arguments.get("host"), arguments.get("under", False), memory.clear_embedding_cache
                ),
                drain_recalls=True,
            )
        if name == "memory_forget":
            judge = getattr(memory.config, "keep_judge", KeepJudgeConfig())
            return await write(
                lambda: listed.forget(arguments["id"], arguments.get("reason", ""), lambda words: tells_no_secret(words, judge)),
                did=time.time(),
            )
        if name == "memory_restore":
            return await write(lambda: listed.restore(arguments["id"]), did=time.time())
        if name.startswith("map_"):
            return _handle_map(server, maps, name, arguments)
        if name.startswith("site_tool_"):
            return _handle_site_tool(server, tools, name, arguments)
        return _error(f"unknown tool {name!r}")

    _protect_arguments(server)
    return server


def _protect_arguments(server: "mcp.server.lowlevel.Server") -> None:
    # The SDK validates before dispatch, and quotes the rejected input in its
    # error. Keep its validation and return a normal MCP error without the value.
    handle = server.request_handlers[types.CallToolRequest]

    async def checked(request: types.CallToolRequest):
        result = await handle(request)
        reply = result.root
        if isinstance(reply, types.CallToolResult) and reply.isError and any(
            isinstance(part, types.TextContent) and part.text.startswith("Input validation error:")
            for part in reply.content
        ):
            return types.ServerResult(_error("Invalid tool arguments."))
        return result

    server.request_handlers[types.CallToolRequest] = checked


def _retain_provenance(server: "mcp.server.lowlevel.Server") -> tuple[Any, str | None]:
    meta = server.request_context.meta
    provenance = (meta.model_extra or {}).get(PROVENANCE_META_KEY) if meta is not None else None
    return provenance, validate_mcp_provenance(provenance)


def _handle_recall(memory: MilaMemMemorySystem, arguments: dict[str, Any]):
    top_k = arguments.get("top_k", RECALL_TOP_K_DEFAULT)
    with_source = arguments.get("with_source") is True
    memories = []
    for rendered, score in memory.recall_scored(query=arguments["query"], top_k=top_k):
        entry = _parse_rendered_entry(rendered, with_source=with_source)
        if score is not None:
            entry["score"] = float(score)
        memories.append(entry)
    # One message can hold several memories. Once one is forgotten, edited, deleted or sealed,
    # nothing would say which of the message's words that is about, so it goes with none of them.
    sourced = [entry for entry in memories if "source" in entry]
    if sourced:
        # Whichever store it's from: leaving a message out is the safe mistake here.
        origin = known_origin(Path(memory.config.canonical_store_path).parent)
        held = withheld_messages(memory._load_raw_store(), memory._load_canonical_store(), origin)
        left_out = {text for _, text in held.sealed | held.changed}
        for entry in sourced:
            if entry["source"] in left_out:
                del entry["source"]
    return {"memories": memories}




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


def _handle_site_tool(
    server: "mcp.server.lowlevel.Server", tools: SiteToolStore, name: str, arguments: dict[str, Any]
):
    origin, tool = arguments["origin"], arguments["name"]
    if not valid_origin(origin):
        return _error("origin must be a bare http(s) origin, such as https://example.com")
    if not valid_tool_name(tool):
        return _error("a tool's name is lowercase letters, digits and underscores, starting with a letter")
    if name == "site_tool_get":
        return {"tool": tools.get(origin, tool)}
    if name == "site_tool_delete":
        return {"deleted": tools.delete(origin, tool)}
    if name == "site_tool_put":
        meta = server.request_context.meta
        provenance = (meta.model_extra or {}).get(PROVENANCE_META_KEY) if meta is not None else None
        reason = validate_map_provenance(provenance)
        if reason is not None:
            return _error(reason)
        if len(json.dumps(arguments["body"])) > MAX_TOOL_BODY_CHARS:
            return _error(f"a tool is limited to {MAX_TOOL_BODY_CHARS} characters of JSON")
        return {"stored": tools.put(origin, arguments["body"], provenance, name=tool)}
    return _error(f"unknown tool {name!r}")


OMP_TOOLS = [
    types.Tool(
        name="remember",
        description="Remember something (OMP RUNTIME 4.1). Provenance comes from the request's _meta, set by the app.",
        inputSchema={"type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"]},
    ),
    types.Tool(
        name="recall",
        description="Recall memories relevant to a query (OMP RUNTIME 4.2).",
        inputSchema={
            "type": "object",
            "properties": {"query": _bounded_string("query"), "limit": {"type": "integer", "minimum": 1, "maximum": 10}},
            "required": ["query"],
        },
    ),
    types.Tool(
        name="lookup",
        description="Read one memory by identifier, and optionally a revision (OMP RUNTIME 4.3).",
        inputSchema={"type": "object", "properties": {"identifier": {"type": "string"}, "rev": {"type": "string"}, "origin": {"type": "string"}}, "required": ["identifier"]},
        annotations=types.ToolAnnotations(readOnlyHint=True),
    ),
    types.Tool(
        name="forget",
        description="Forget a memory everywhere its tombstone reaches (OMP RUNTIME 4.4). Skink seals: the text is never served or exported again, and never erased.",
        inputSchema={
            "type": "object",
            "properties": {
                "identifier": {"type": "string"},
                "reason": {"enum": ["user_request", "legal", "retention_expiry", "error"]},
                "rev": {"type": "string"},
                "origin": {"type": "string"},
            },
            "required": ["identifier", "reason"],
        },
        annotations=types.ToolAnnotations(destructiveHint=True),
    ),
]


def build_omp_server(runtime: OmpRuntime) -> "mcp.server.lowlevel.Server":
    """The OMP runtime surface. Like the HEAMS surface, only the app connects
    to it, so `forget` is harness-only by construction."""
    server = mcp.server.lowlevel.Server("skink-memory-omp", instructions=json.dumps(CAPABILITIES))

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return OMP_TOOLS

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]):
        if name == "remember":
            meta = server.request_context.meta
            provenance = (meta.model_extra or {}).get(PROVENANCE_META_KEY) if meta is not None else None
            reason = validate_mcp_provenance(provenance)
            if reason is not None:
                return _error(reason)
            return runtime.remember(arguments, provenance=provenance)
        if name == "recall":
            return runtime.recall(arguments)
        if name == "lookup":
            return runtime.lookup(arguments)
        if name == "forget":
            return runtime.forget(arguments)
        return _error(f"unknown tool {name!r}")

    _protect_arguments(server)
    return server


async def serve_omp_stdio(runtime: OmpRuntime) -> None:
    server = build_omp_server(runtime)
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


async def serve_stdio(memory: BaseMemorySystem, maps: AgentMapStore) -> None:
    client_model = ClientModel()
    set_client_completer(client_model.complete)
    server = build_server(memory, maps, client_model)
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
