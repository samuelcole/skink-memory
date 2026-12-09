"""Agent maps kept beside the memory system, one record per site origin.

A map is how a site works, learned from the user's own browsing, so it's
personal like a memory and lives in the same storage. It isn't a memory,
though: it's never embedded or recalled, so it can't crowd recall or be
mistaken for one by the app's disclosure guard. Each change is a new
revision that supersedes the last; deleting marks the current revision
invalid rather than erasing it. Only the newest MAX_REVISIONS are kept.

The agent's own tools for a site are kept the same way, one record per site
and tool name (SiteToolStore): the map holds only their index, each tool's
name and description, and a tool's code and input schema load when it runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import re
from urllib.parse import urlsplit

MAX_REVISIONS = 20
MAX_BODY_CHARS = 64_000
MAX_TOOL_BODY_CHARS = 16_000
_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def valid_origin(origin: str) -> bool:
    parts = urlsplit(origin)
    return (
        parts.scheme in ("http", "https")
        and bool(parts.netloc)
        and parts.path == ""
        and not parts.query
        and not parts.fragment
        and origin == f"{parts.scheme}://{parts.netloc}"
    )


def valid_tool_name(name: str) -> bool:
    return isinstance(name, str) and _TOOL_NAME.fullmatch(name) is not None


class AgentMapStore:
    SUBDIR = "agent-maps"
    KIND = "agent_map"
    MAX_BODY = MAX_BODY_CHARS

    # The server runs each request as its own asyncio task. put() and delete()
    # read, change and write a record with no await in between, so two calls
    # for one site can't interleave; adding an await there would need a lock.
    def __init__(self, storage_dir: Path):
        self.dir = storage_dir / self.SUBDIR

    def _path(self, origin: str, name: str | None = None) -> Path:
        key = origin if name is None else f"{origin}#{name}"
        return self.dir / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"

    def _read(self, origin: str, name: str | None = None) -> dict[str, Any] | None:
        path = self._path(origin, name)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def _write(self, record: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(record["origin"], record.get("name"))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1))
        os.replace(tmp, path)

    @staticmethod
    def _current(record: dict[str, Any]) -> dict[str, Any] | None:
        latest = record["revisions"][-1] if record["revisions"] else None
        if latest is None or latest["valid_until"] is not None:
            return None
        return {
            "identifier": record["identifier"],
            "origin": record["origin"],
            **({"name": record["name"]} if "name" in record else {}),
            "revision": latest["id"],
            "supersedes": latest["supersedes"],
            "created_at": latest["created_at"],
            "provenance": latest["provenance"],
            "body": latest["body"],
        }

    def records(self) -> list[dict[str, Any]]:
        """Every site's whole record, revisions included, for export."""
        if not self.dir.exists():
            return []
        return [json.loads(p.read_text()) for p in sorted(self.dir.glob("*.json"))]

    def record(self, origin: str, name: str | None = None) -> dict[str, Any] | None:
        return self._read(origin, name)

    def restore(self, record: dict[str, Any]) -> None:
        """Stores an imported site's record. The caller has checked the site has none here."""
        record["revisions"] = record["revisions"][-MAX_REVISIONS:]
        self._write(record)

    def get(self, origin: str, name: str | None = None) -> dict[str, Any] | None:
        record = self._read(origin, name)
        return self._current(record) if record else None

    def list(self) -> list[dict[str, Any]]:
        current = (self._current(record) for record in self.records())
        return [m for m in current if m is not None]

    def put(
        self, origin: str, body: dict[str, Any], provenance: dict[str, Any], name: str | None = None
    ) -> bool:
        """Stores `body` as the newest revision. False when it's unchanged."""
        record = self._read(origin, name) or {
            "identifier": str(uuid.uuid4()),
            "origin": origin,
            **({"name": name} if name is not None else {}),
            "revisions": [],
        }
        revisions = record["revisions"]
        latest = revisions[-1] if revisions else None
        if latest and latest["valid_until"] is None and latest["body"] == body:
            return False
        revisions.append(
            {
                "id": str(uuid.uuid4()),
                "supersedes": latest["id"] if latest else None,
                "created_at": _now(),
                "valid_until": None,
                "provenance": provenance,
                "body": body,
            }
        )
        record["revisions"] = revisions[-MAX_REVISIONS:]
        self._write(record)
        return True

    def delete(self, origin: str, name: str | None = None) -> bool:
        record = self._read(origin, name)
        if not record or self._current(record) is None:
            return False
        record["revisions"][-1]["valid_until"] = _now()
        self._write(record)
        return True


class SiteToolStore(AgentMapStore):
    """The agent's own tools, one record per site and tool name."""

    SUBDIR = "site-tools"
    KIND = "site_tool"
    MAX_BODY = MAX_TOOL_BODY_CHARS
