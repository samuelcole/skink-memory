"""The Open Memory Protocol runtime (RUNTIME.md v0.1, Part 4) over a MilaMem
store: remember, recall, lookup and forget.

It reads and writes the same files as MilaMem and the exchange
(omp_exchange.py), so a memory remembered here is recalled by the HEAMS
surface and exported like any other. Writes don't go through MilaMem's
retain: its duplicate check and consolidation judge would decide outcomes
the receiving rule (RUNTIME 3.2) has to decide.

A revision keeps its memory's identifier in the record's metadata, and its
`rev` is a hash over the identifier, its parents and its text. Heads are the
revisions no other revision of the memory supersedes.

Forget seals, as a foreign tombstone does at import: the revisions it covers
are never recalled, looked up or exported again, and its tombstone travels
in every export, but their text stays on disk. RUNTIME 3.4 says forget
erases; Skink never erases text, and its capability declaration says so."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skink_memory.engine.heams_api.api import BaseMemorySystem

from skink_memory import omp_exchange as exchange
from skink_memory.private_files import write_private
from skink_memory.provenance import PROVENANCE_META_KEY

REQUEST_FIELDS = (
    "body", "media_type", "body_encoding", "title", "tags", "path", "valid_from", "valid_until", "links",
    "evidence", "identifier", "origin", "supersedes", "space", "session_id", "provenance_hint", "idempotency_key",
)
DESCRIPTIVE_FIELDS = ("title", "tags", "path", "valid_from", "valid_until", "links", "evidence")
# Request fields Skink accepts but doesn't act on: provenance comes from the
# app (CONTRACT.md), and a Skink store has no spaces.
UNUSED_REQUEST_FIELDS = ("provenance_hint", "space")
WITHHELD_ON_READ = ("scope", "access", "checksum", "tombstone", "tombstones", "protocol_version", exchange.LOCAL_STATE_KEY, exchange.FORGOTTEN_KEY)
RECALL_LIMIT_DEFAULT = 5
RECALL_LIMIT_MAX = 10
RECALL_CANDIDATES = 30
MAX_QUERY_CHARS = 1000
IDEMPOTENCY_FILE = "omp-idempotency.json"
IDEMPOTENCY_SECONDS = 7 * 24 * 3600
# Skink has one user, and only the app reaches this surface.
USER = {"id": "user", "kind": "human"}

CAPABILITIES = {
    "protocol_version": exchange.PROTOCOL_VERSION,
    "runtime": {
        "calls": {"remember": True, "recall": True, "lookup": True, "forget": "harness-only", "observe": False, "decorate": False},
        "bindings": ["tools"],
        "system_fields": "ignore",
        "recall": {"shape": False, "extra_parameters": [], "risk_assessed": False},
        "async_remember": False,
    },
    "skink.forget": "seals",
}

INVALID = {"receipt": {"outcome": "rejected", "reason": "invalid"}}


class OmpRuntime:
    def __init__(self, storage_dir: Path, memory: BaseMemorySystem):
        self.storage_dir = storage_dir
        self.memory = memory

    # 4.1 remember

    def remember(self, request: Any, *, provenance: dict[str, Any]) -> dict[str, Any]:
        """`provenance` is the app's, from the request's `_meta` (CONTRACT.md)."""
        if isinstance(request, str):
            request = {"body": request}
        if not isinstance(request, dict):
            return INVALID
        key = request.get("idempotency_key")
        if isinstance(key, str):
            return self._once(f"remember:{key}", lambda: self._remember(request, provenance))
        return self._remember(request, provenance)

    def _remember(self, request: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
        ignored = sorted(
            {k for k in request if k not in REQUEST_FIELDS and not k.startswith(".")} | {k for k in UNUSED_REQUEST_FIELDS if k in request}
        )
        fields = _fields(request)
        if fields is None:
            return INVALID
        if any(_self_supersedes(link, request.get("identifier")) for link in fields.get("links", [])):
            fields["links"] = [l for l in fields["links"] if not _self_supersedes(l, request.get("identifier"))]
            ignored = sorted({*ignored, "links"})

        store = _Store(self.storage_dir)
        identifier, supersedes = request.get("identifier"), request.get("supersedes")
        if identifier is None and supersedes is None:
            record_id = uuid.uuid4().hex
            identifier = exchange.omp_identifier(record_id)
            rev = exchange.mint_rev(identifier, [], request["body"])
            store.append(record_id, request["body"], {PROVENANCE_META_KEY: provenance, **_fields_meta(fields)})
            store.save()
            return _response(identifier, rev, {"outcome": "created"}, ignored)

        if not isinstance(identifier, str) or not _strings(supersedes):
            return INVALID
        key = (request.get("origin", store.origin), identifier)
        revisions = store.revisions(key)
        if not revisions:
            return {"receipt": {"outcome": "rejected", "reason": "unknown_identifier"}}
        if any("rev" not in t for t in store.tombstones(key)):
            return {"receipt": {"outcome": "rejected", "reason": "forgotten"}}
        held = {rev: record for record, rev, _ in revisions}
        if not all(parent in held for parent in supersedes):
            return INVALID

        rev = exchange.mint_rev(identifier, supersedes, request["body"])
        if rev not in held:
            revision = {"origin": key[0], "identifier": identifier, "parents": list(supersedes)}
            store.append(
                uuid.uuid4().hex,
                request["body"],
                {PROVENANCE_META_KEY: provenance, **_fields_meta(fields), exchange.REVISION_META_KEY: revision},
                supersedes=[held[parent] for parent in supersedes],
            )
            store.save()
        heads = store.heads(key)
        if len(heads) > 1:
            receipt = {"outcome": "branched", "heads": heads, "conflict": _conflict(identifier, heads)}
        else:
            receipt = {"outcome": "updated"}
        return _response(identifier, rev, receipt, ignored)

    # 4.2 recall

    def recall(self, request: dict[str, Any]) -> dict[str, Any]:
        query = request.get("query")
        if not isinstance(query, str) or not 1 <= len(query) <= MAX_QUERY_CHARS:
            return {"error": "invalid"}
        limit = request.get("limit", RECALL_LIMIT_DEFAULT)
        limit = max(1, min(RECALL_LIMIT_MAX, limit if isinstance(limit, int) else RECALL_LIMIT_DEFAULT))
        rendered = self.memory.recall(query=query, top_k=RECALL_CANDIDATES)

        store = _Store(self.storage_dir)
        served: dict[str, list[tuple[Any, tuple[str, str, str]]]] = {}
        for key in store.keys():
            heads = store.heads(key)
            for record, rev, _ in store.revisions(key):
                if rev in heads and not store.sealed(record) and record.status == "active":
                    served.setdefault(record.content, []).append((record, (*key, rev), len(heads) > 1))

        results, seen = [], set()
        for entry in rendered:
            for record, identity, conflicted in served.get(_rendered_content(entry), []):
                if record.id in seen:
                    continue
                seen.add(record.id)
                memory = store.view(record, identity)
                if not _matches(memory, request):
                    continue
                result = {"memory": memory}
                if conflicted:
                    result["conflict"] = _conflict(identity[1], store.heads(identity[:2]))
                results.append(result)
        return {"results": results[:limit]}

    # 4.3 lookup

    def lookup(self, request: dict[str, Any]) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        identifier = request.get("identifier")
        if not isinstance(identifier, str):
            return {"error": "not_found"}
        key = (request.get("origin", store.origin), identifier)
        revisions = store.revisions(key)
        heads = store.heads(key)
        wanted = request.get("rev")
        chosen = [(record, rev) for record, rev, _ in revisions if (rev == wanted if wanted is not None else rev in heads)]
        results = []
        for record, rev in chosen:
            if store.sealed(record):
                continue
            result = {"memory": store.view(record, (*key, rev))}
            if wanted is None and len(heads) > 1:
                result["conflict"] = _conflict(identifier, heads)
            results.append(result)
        return {"results": results} if results else {"error": "not_found"}

    # 4.4 forget

    def forget(self, request: dict[str, Any]) -> dict[str, Any]:
        key = request.get("idempotency_key")
        if isinstance(key, str):
            return self._once(f"forget:{key}", lambda: self._forget(request))
        return self._forget(request)

    def _forget(self, request: dict[str, Any]) -> dict[str, Any]:
        rejected = lambda reason: {"receipt": {"outcome": "rejected", "reason": reason}}  # noqa: E731
        if request.get("reason") not in exchange.TOMBSTONE_REASONS:
            return rejected("invalid")
        store = _Store(self.storage_dir)
        identifier = request.get("identifier")
        if not isinstance(identifier, str):
            return rejected("not_found")
        key = (request.get("origin", store.origin), identifier)
        revisions = store.revisions(key)
        if not revisions:
            return rejected("not_found")
        rev = request.get("rev")
        if rev is not None and rev not in {r for _, r, _ in revisions}:
            return rejected("invalid")
        tombstones = store.tombstones(key)
        already = exchange._covers(tombstones, rev) if rev is not None else any("rev" not in t for t in tombstones)
        if not already:
            now = datetime.now(timezone.utc)
            at = now.isoformat().replace("+00:00", "Z")
            tombstone = {"identifier": identifier, "origin": key[0], **({"rev": rev} if rev is not None else {})}
            tombstone.update(forgotten_at=at, reason=request["reason"], provenance=[{**USER, "contribution": "forgot", "at": at}])
            store.add_tombstone(revisions[0][0], tombstone)
            for record, held_rev, _ in revisions:
                if exchange._covers([tombstone], held_rev):
                    store.seal(record, now.timestamp())
            store.save()
        return {"receipt": {"outcome": "forgotten"}}

    # Idempotency keys (4.1), kept for a week

    def _once(self, key: str, call) -> dict[str, Any]:
        path = self.storage_dir / IDEMPOTENCY_FILE
        kept = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if key in kept:
            return kept[key]["response"]
        response = call()
        now = time.time()
        kept = {k: v for k, v in kept.items() if now - v["at"] < IDEMPOTENCY_SECONDS}
        kept[key] = {"at": now, "response": response}
        write_private(path, json.dumps(kept))
        return response


class _Store:
    """One read of the MilaMem files, grouped into memories and revisions."""

    def __init__(self, storage_dir: Path):
        self.storage_dir = storage_dir
        self.origin = exchange.store_origin(storage_dir)
        self.raw, self.canonical = exchange.load_stores(storage_dir)
        self._index()

    def _index(self) -> None:
        self.groups: dict[tuple[str, str], list[int]] = {}
        for index, record in enumerate(self.canonical.records):
            origin, identifier, _ = exchange._identity(record, self.origin)
            self.groups.setdefault((origin, identifier), []).append(index)
        self.tombstone_index = exchange._tombstone_index(self.canonical.records, self.origin)

    def keys(self) -> list[tuple[str, str]]:
        return list(self.groups)

    def revisions(self, key: tuple[str, str]) -> list[tuple[Any, str, set[str]]]:
        """(record, rev, the revs it supersedes) per held revision."""
        result = []
        for index in self.groups.get(key, []):
            record = self.canonical.records[index]
            if exchange._is_placeholder(record):
                continue
            result.append((record, exchange._identity(record, self.origin)[2], _older(record)))
        return result

    def heads(self, key: tuple[str, str]) -> list[str]:
        revisions = self.revisions(key)
        older = set().union(*(o for _, _, o in revisions)) if revisions else set()
        return sorted({rev for _, rev, _ in revisions if rev not in older})

    def tombstones(self, key: tuple[str, str]) -> list[dict[str, Any]]:
        return self.tombstone_index.get(key, [])

    def sealed(self, record) -> bool:
        return exchange._sealed(record, self.origin, self.tombstone_index)

    def append(self, record_id: str, content: str, metadata: dict[str, Any], *, supersedes: list = ()) -> None:
        record = exchange.append_record(
            self.raw, self.canonical, record_id, content, metadata, exchange.next_sequence(self.raw, self.canonical)
        )
        self.canonical.pending_consolidation_ids.append(record.id)
        for parent in supersedes:
            if parent.status == "active":
                self._replace(parent, status="superseded", superseded_by=record.id)
        self._index()

    def add_tombstone(self, holder, tombstone: dict[str, Any]) -> None:
        metadata = {**holder.metadata, exchange.TOMBSTONES_META_KEY: [*(holder.metadata.get(exchange.TOMBSTONES_META_KEY) or []), tombstone]}
        self._replace(holder, metadata=metadata)
        self._index()

    def seal(self, record, at: float) -> None:
        """Deleted for recall and never exported again; the text stays."""
        current = next(r for r in self.canonical.records if r.id == record.id)
        self._replace(current, status="deleted", deleted_at=at)
        if record.id in self.canonical.pending_consolidation_ids:
            self.canonical.pending_consolidation_ids.remove(record.id)

    def _replace(self, record, **update) -> None:
        index = next(i for i, r in enumerate(self.canonical.records) if r.id == record.id)
        self.canonical.records[index] = self.canonical.records[index].model_copy(update=update)

    def save(self) -> None:
        exchange.save_stores(self.storage_dir, self.raw, self.canonical)

    def view(self, record, identity: tuple[str, str, str]) -> dict[str, Any]:
        """The memory as RUNTIME 4.0 shapes it, without what 1.2 withholds."""
        origin, identifier, rev = identity
        imported = record.metadata.get(exchange.OMP_META_KEY)
        skink_provenance = record.metadata.get(PROVENANCE_META_KEY)
        if imported is not None and exchange.REVISION_META_KEY not in record.metadata:
            messages = exchange.withheld_messages(self.raw, self.canonical, self.origin)
            held = exchange.without_message(imported["object"], origin, messages.sealed)
            held = exchange.without_message(held, origin, messages.changed, exchange.CHANGED)
            memory = {k: v for k, v in held.items() if k not in WITHHELD_ON_READ}
            memory["provenance"] = [*(memory.get("provenance") or []), *_contributors(skink_provenance, self.origin)]
        else:
            fields = record.metadata.get(exchange.FIELDS_META_KEY) or {}
            memory = {"media_type": "text/plain", **fields}
            if isinstance(skink_provenance, dict) and skink_provenance.get("at"):
                memory["created_at"] = skink_provenance["at"]
            memory["provenance"] = _contributors(skink_provenance, self.origin)
            revision = record.metadata.get(exchange.REVISION_META_KEY)
            if revision is not None:
                memory["links"] = [*(fields.get("links") or []), *({"target": identifier, "rel": "supersedes", "rev": p} for p in revision["parents"])]
        memory.update(identifier=identifier, rev=rev, body=record.content, **exchange._forgotten(record))
        if origin != self.origin:
            memory["origin"] = origin
        if record.status == "deleted" and record.deleted_at is not None:
            memory["valid_until"] = exchange._iso_from_timestamp(record.deleted_at)
        if not memory["provenance"]:
            del memory["provenance"]
        return memory


def _older(record) -> set[str]:
    revision = record.metadata.get(exchange.REVISION_META_KEY)
    if revision is not None:
        return set(revision["parents"])
    imported = record.metadata.get(exchange.OMP_META_KEY)
    return exchange._older_revs(imported["object"]) if imported is not None else set()


def _contributors(provenance: Any, local_origin: str) -> list[dict[str, Any]]:
    """Skink's app-set provenance (CONTRACT.md) as OMP contributors."""
    if not isinstance(provenance, dict):
        return []
    entry = {
        "user_turn": {**USER, "contribution": "authored"},
        "observed": {"id": "skink:observer", "kind": "system", "contribution": "authored"},
        "inferred": {"id": "skink:agent", "kind": "agent", "contribution": "authored"},
        "import": {"id": local_origin, "kind": "system", "contribution": "imported"},
    }.get(provenance.get("source"))
    if entry is None:
        return []
    return [{**entry, "at": provenance["at"]} if provenance.get("at") else entry]


def _fields(request: dict[str, Any]) -> dict[str, Any] | None:
    """The request's descriptive and extension fields, or None if a field
    Skink can't hold is malformed or unsupported."""
    body = request.get("body")
    if not isinstance(body, str) or not 1 <= len(body) <= exchange.MAX_BODY_CHARS or "body_encoding" in request:
        return None
    media_type = request.get("media_type", "text/plain")
    if not isinstance(media_type, str) or media_type.split(";")[0].strip().lower() not in exchange.TEXT_MEDIA_TYPES:
        return None
    fields = {k: request[k] for k in DESCRIPTIVE_FIELDS if k in request}
    if media_type != "text/plain":
        fields["media_type"] = media_type
    if "tags" in fields and not _strings(fields["tags"]):
        return None
    if any(k in fields and not isinstance(fields[k], str) for k in ("title", "path")):
        return None
    if any(k in fields and exchange._parse_timestamp(fields[k]) is None for k in ("valid_from", "valid_until")):
        return None
    links = fields.get("links")
    if links is not None and not (isinstance(links, list) and all(isinstance(l, dict) and isinstance(l.get("target"), str) for l in links)):
        return None
    if "evidence" in fields and not isinstance(fields["evidence"], list):
        return None
    fields.update({k: v for k, v in request.items() if k.startswith(".")})
    return fields


def _fields_meta(fields: dict[str, Any]) -> dict[str, Any]:
    return {exchange.FIELDS_META_KEY: fields} if fields else {}


def _self_supersedes(link: dict[str, Any], identifier: Any) -> bool:
    return link.get("rel") == "supersedes" and link.get("target") == identifier


def _strings(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) for v in value)


def _response(identifier: str, rev: str, receipt: dict[str, Any], ignored: list[str]) -> dict[str, Any]:
    if ignored:
        receipt = {**receipt, "ignored": ignored}
    return {"identifier": identifier, "rev": rev, "receipt": receipt}


def _conflict(identifier: str, heads: list[str]) -> str:
    return "conflict:" + hashlib.sha256("\n".join([identifier, *sorted(heads)]).encode()).hexdigest()[:16]


def _rendered_content(rendered: str) -> str:
    try:
        parsed = json.loads(rendered)
    except (json.JSONDecodeError, ValueError):
        return rendered
    return parsed["content"] if isinstance(parsed, dict) and "content" in parsed else rendered


def _matches(memory: dict[str, Any], request: dict[str, Any]) -> bool:
    """RUNTIME 4.2's filters: tags (all of them), path prefix, when it was
    written, and validity at `valid_at` (default now)."""
    tags = request.get("tags")
    if isinstance(tags, list) and not set(tags) <= set(memory.get("tags") or []):
        return False
    prefix = request.get("path_prefix")
    if isinstance(prefix, str) and not str(memory.get("path", "")).startswith(prefix):
        return False
    created = exchange._parse_timestamp(memory.get("created_at"))
    after, before = exchange._parse_timestamp(request.get("created_after")), exchange._parse_timestamp(request.get("created_before"))
    if (after is not None or before is not None) and created is None:
        return False
    if after is not None and created < after or before is not None and created >= before:
        return False
    at = exchange._parse_timestamp(request.get("valid_at")) or time.time()
    valid_from, valid_until = exchange._parse_timestamp(memory.get("valid_from")), exchange._parse_timestamp(memory.get("valid_until"))
    return (valid_from is None or valid_from <= at) and (valid_until is None or at < valid_until)
