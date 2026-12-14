"""Provenance validation shared by the server's retain tool and the importer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from skink_memory.agent_maps import valid_origin

PROVENANCE_META_KEY = "skink/provenance"
REQUIRED_KEYS = ("source", "chat_id", "at", "site", "fragment")


MCP_RETAIN_SOURCES = ("user_turn", "observed", "inferred", "conversation")


def validate_mcp_provenance(value: Any) -> str | None:
    """Returns a refusal reason, or None if `value` is provenance a retain call
    reached over MCP may store. Over MCP, only `source` in MCP_RETAIN_SOURCES is
    allowed: `user_turn` for what the user typed, `observed`/`inferred` for
    what the app learned from the user's own browsing (SKK-57), and
    `conversation` for what it heard in a conversation the user let it
    observe (SKK-165). All four are
    app-set only: the agent's own endpoint offers `recall` alone, never
    `retain` (distro/memory/CONTRACT.md), so a model can never claim one."""
    reason = _validate_shape(value)
    if reason is not None:
        return reason
    source = value["source"]
    if source not in MCP_RETAIN_SOURCES:
        return f"retain over MCP requires provenance source one of {MCP_RETAIN_SOURCES}"
    if source in ("observed", "inferred"):
        site = value.get("site")
        if not isinstance(site, str) or not valid_origin(site):
            return (
                "observed/inferred provenance requires site to be a bare http(s) "
                "origin, such as https://example.com"
            )
    if source == "conversation" and (
        value.get("site") is not None or not _valid_conversation(value.get("conversation"))
    ):
        return (
            "conversation provenance requires site null and conversation: "
            "{id, title, lines: [first, last]} naming where it was heard"
        )
    return None


def _valid_conversation(value: Any) -> bool:
    """SKK-165: what Skink heard in a conversation the user let it observe
    must say which conversation, and which lines, so a recollection can be
    traced back to what was actually said."""
    if not isinstance(value, dict):
        return False
    conversation_id, title, lines = value.get("id"), value.get("title"), value.get("lines")
    if not isinstance(conversation_id, str) or not conversation_id:
        return False
    if not isinstance(title, str):
        return False
    if not isinstance(lines, list) or len(lines) != 2:
        return False
    first, last = lines
    if any(isinstance(n, bool) or not isinstance(n, int) for n in (first, last)):
        return False
    return 0 <= first <= last


def _validate_shape(value: Any) -> str | None:
    if not isinstance(value, dict):
        return "retain requires provenance set by the app"
    if not all(key in value for key in REQUIRED_KEYS):
        return "retain requires provenance set by the app"
    if not isinstance(value["source"], str) or not isinstance(value["chat_id"], str):
        return "retain requires provenance set by the app"
    if not isinstance(value["at"], str):
        return "retain requires provenance set by the app"
    return None


MAP_SOURCES = ("app_learned", "agent_saved", "community", "user_edited")


def validate_map_provenance(value: Any) -> str | None:
    """Returns a refusal reason, or None if `value` is provenance a map_put
    call may store. `import` is refused: only the import command brings maps
    in from a bundle, and it labels them itself (omp_maps.py)."""
    if (
        not isinstance(value, dict)
        or value.get("source") not in MAP_SOURCES
        or not isinstance(value.get("chat_id"), str)
        or not isinstance(value.get("at"), str)
    ):
        return f"map_put requires provenance set by the app, with source one of {MAP_SOURCES}"
    return None


def import_provenance() -> dict[str, Any]:
    return {
        "source": "import",
        "chat_id": "import",
        "at": datetime.now(timezone.utc).isoformat(),
        "site": None,
        "fragment": None,
    }
