"""Checks an export against Open Memory Protocol SPEC.md v0.6.1 (memory
object, tombstones, manifest). Standalone, with no Skink imports, so another
implementation's tests can use it unchanged. Returns a list of problems; an
empty list means the export conforms to the minimal profile."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MIME = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*(\s*;.*)?$", re.IGNORECASE)
REQUIRED_MANIFEST = ("protocol_version", "origin", "exported_at", "intent")
INTENTS = ("copy", "move", "federation")
SELECTIONS = ("snapshot", "selection", "history")
TOMBSTONE_FIELDS = ("identifier", "rev", "origin", "checksum", "forgotten_at", "reason", "provenance")
TOMBSTONE_REASONS = ("user_request", "legal", "retention_expiry", "error")
CONTENT_FIELDS = ("body", "title", "tags", "links", "path", "media_type", "valid_from", "valid_until")
PROVENANCE_KINDS = ("human", "agent", "system")


def validate_export(export: dict[str, Any]) -> list[str]:
    """An inline-form export (SPEC 4.1): manifest fields at the top level,
    with `tombstones` and `memories` carried inline."""
    problems: list[str] = []
    if "manifest" in export:
        problems.append("inline form carries the manifest fields at the top level, not under `manifest`")
    for field in REQUIRED_MANIFEST:
        if not isinstance(export.get(field), str) or not export.get(field):
            problems.append(f"manifest: `{field}` is required")
    if export.get("intent") not in INTENTS:
        problems.append(f"manifest: `intent` must be one of {INTENTS}")
    if export.get("selection", "snapshot") not in SELECTIONS:
        problems.append(f"manifest: `selection` must be one of {SELECTIONS}")
    if not _is_time(export.get("exported_at")):
        problems.append("manifest: `exported_at` isn't ISO 8601")
    keys = list(export)
    if "tombstones" in export and "memories" in export and keys.index("tombstones") > keys.index("memories"):
        problems.append("inline form puts `tombstones` before `memories`")

    memories = export.get("memories", [])
    tombstones = export.get("tombstones", [])
    if not isinstance(memories, list) or not isinstance(tombstones, list):
        return problems + ["`memories` and `tombstones` must be lists"]
    for index, tombstone in enumerate(tombstones):
        problems += [f"tombstones[{index}]: {p}" for p in validate_tombstone(tombstone)]
    seen: dict[tuple[str, str], set[str]] = {}
    for index, memory in enumerate(memories):
        problems += [f"memories[{index}]: {p}" for p in validate_memory(memory)]
        key = (memory.get("origin", export.get("origin")), memory.get("identifier"))
        revs = seen.setdefault(key, set())
        if memory.get("rev") in revs:
            problems.append(f"memories[{index}]: `rev` {memory.get('rev')!r} repeats within {key}")
        revs.add(memory.get("rev"))
    if export.get("selection", "snapshot") == "snapshot":
        for key, revs in seen.items():
            if len(revs) > 1 and not _concurrent_heads(memories, key, export.get("origin")):
                problems.append(f"snapshot carries more than one revision of {key}; declare `history`")
    covered = {(t.get("origin", export.get("origin")), t.get("identifier"), t.get("rev")) for t in tombstones}
    for index, memory in enumerate(memories):
        origin = memory.get("origin", export.get("origin"))
        if (origin, memory.get("identifier"), None) in covered or (origin, memory.get("identifier"), memory.get("rev")) in covered:
            problems.append(f"memories[{index}]: a tombstone in the same export covers it (SPEC 3.3.4)")
    return problems


def validate_memory(memory: Any) -> list[str]:
    if not isinstance(memory, dict):
        return ["not an object"]
    problems = []
    identifier = memory.get("identifier")
    if not isinstance(identifier, str) or not UUID.match(identifier):
        problems.append(f"`identifier` {identifier!r} isn't a lowercase RFC 9562 UUID")
    if not isinstance(memory.get("rev"), str) or not memory.get("rev"):
        problems.append("`rev` is required and must be a non-empty string")
    if not isinstance(memory.get("media_type"), str) or not MIME.match(memory["media_type"]):
        problems.append("`media_type` is required and must be a MIME type")
    if not _is_time(memory.get("created_at")):
        problems.append("`created_at` is required and must be ISO 8601")
    if not isinstance(memory.get("body"), str):
        problems.append("`body` is required and must be a string")
    for field in ("valid_from", "valid_until", "updated_at"):
        if field in memory and not _is_time(memory[field]):
            problems.append(f"`{field}` isn't ISO 8601")
    ancestors = memory.get("ancestors")
    if ancestors is not None and not (isinstance(ancestors, list) and all(isinstance(a, str) and a for a in ancestors)):
        problems.append("`ancestors` must be a list of rev strings")
    if isinstance(ancestors, list) and memory.get("rev") in ancestors:
        problems.append("`ancestors` must not contain the revision's own `rev`")
    for link in memory.get("links") or []:
        if not isinstance(link, dict) or not isinstance(link.get("rel"), str):
            problems.append("every link needs a string `rel`")
        elif "target" not in link and link.get("dangling") is not True:
            problems.append("a link without `target` must be `dangling: true`")
    for entry in memory.get("provenance") or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or entry.get("kind") not in PROVENANCE_KINDS:
            problems.append("every provenance entry needs a string `id` and a `kind` of human, agent or system")
    return problems


def validate_tombstone(tombstone: Any) -> list[str]:
    if not isinstance(tombstone, dict):
        return ["not an object"]
    problems = []
    if not isinstance(tombstone.get("identifier"), str):
        problems.append("`identifier` is required")
    leaked = [field for field in CONTENT_FIELDS if field in tombstone]
    if leaked:
        problems.append(f"carries content-derived fields {leaked} (SPEC 3.3.4)")
    if "checksum" in tombstone and "rev" not in tombstone:
        problems.append("`checksum` is only permitted with `rev`")
    if "reason" in tombstone and tombstone["reason"] not in TOMBSTONE_REASONS:
        problems.append(f"`reason` must be one of {TOMBSTONE_REASONS}")
    if "forgotten_at" in tombstone and not _is_time(tombstone["forgotten_at"]):
        problems.append("`forgotten_at` isn't ISO 8601")
    if tombstone.get("tombstone") is True:
        problems.append("v0.6.1 tombstones are records in `tombstones`, not flagged objects")
    return problems


def _concurrent_heads(memories: list[dict], key: tuple, export_origin: str | None) -> bool:
    revisions = [m for m in memories if (m.get("origin", export_origin), m.get("identifier")) == key]
    superseded = {
        link.get("rev")
        for m in revisions
        for link in m.get("links") or []
        if link.get("rel") == "supersedes" and link.get("target") == key[1]
    } | {a for m in revisions for a in m.get("ancestors") or []}
    return not any(m.get("rev") in superseded for m in revisions)


def _is_time(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True
