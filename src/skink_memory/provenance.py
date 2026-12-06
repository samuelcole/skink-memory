"""Provenance validation shared by the server's retain tool and the importer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

PROVENANCE_META_KEY = "skink/provenance"
REQUIRED_KEYS = ("source", "chat_id", "at", "site", "fragment")


def validate_mcp_provenance(value: Any) -> str | None:
    """Returns a refusal reason, or None if `value` is provenance a retain call
    reached over MCP may store. Over MCP, only `source: "user_turn"` is allowed."""
    reason = _validate_shape(value)
    if reason is not None:
        return reason
    if value["source"] != "user_turn":
        return 'retain over MCP requires provenance source "user_turn"'
    return None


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


MAP_SOURCES = ("app_learned", "agent_saved", "community")


def validate_map_provenance(value: Any) -> str | None:
    """Returns a refusal reason, or None if `value` is provenance a map_put
    call may store. `import` is reserved for the import command, as for
    memories, so an imported map can never pass as one the app learned."""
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
