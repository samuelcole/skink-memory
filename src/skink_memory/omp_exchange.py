"""Lossless export and import of a MilaMem store as Open Memory Protocol
objects (OMP v0.6 editors' draft). CLI-only, never an MCP tool.

Export reads MilaMem's raw and canonical stores directly, so it carries
everything recall can't reach: deleted and superseded records, lineage and
the delete requests in the raw log. A Skink delete is an invalidation
(`valid_until`), never an OMP forget, so deleted memories keep their content.

Import never trusts what a bundle claims about itself. Every imported memory
is recalled with `source: "import"`; the object as it arrived is kept under
`skink/omp` so it re-exports unchanged, unknown fields included. A bundle can
retire its own memories, never ones already here or from another origin.

Learned agent maps travel in the same bundle (omp_maps.py)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from heams_memory_milamem.design.storage_type.canonical_projection import (
    CanonicalMemoryProvenance,
    CanonicalMemoryRecord,
)
from heams_memory_milamem.design.storage_type.raw_records import RawMemoryRecord
from heams_memory_milamem.design.storage_type.repository import (
    load_canonical_store,
    load_raw_store,
    save_canonical_store,
    save_raw_store,
)

from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import DEFAULT_EMBEDDING, build_memory_system
from skink_memory.omp_maps import export_maps, import_envelope, import_maps, is_map_object
from skink_memory.provenance import PROVENANCE_META_KEY, import_provenance

PROTOCOL_VERSION = "0.6"
OMP_META_KEY = "skink/omp"
RAW_LOG_META_KEY = "skink/omp_raw"
RAW_LOG_ORIGIN_META_KEY = "skink/omp_raw_origin"
LOCAL_STATE_KEY = "skink.local"
ORIGIN_FILE = "skink-origin"
TEXT_MEDIA_TYPES = ("text/plain", "text/markdown")
MAX_BODY_CHARS = 4000
STORE_SCHEMA_VERSION = 1
RETIRED_STATUSES = ("deleted", "superseded")


class BundleError(ValueError):
    """The bundle as a whole isn't an OMP bundle; nothing was imported."""


def store_origin(storage_dir: Path) -> str:
    """The OMP `origin` of this store, generated once and kept with it."""
    path = storage_dir / ORIGIN_FILE
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    storage_dir.mkdir(parents=True, exist_ok=True)
    origin = f"skink:{uuid.uuid4()}"
    path.write_text(origin + "\n", encoding="utf-8")
    return origin


def export_bundle(storage_dir: Path, *, now: datetime | None = None) -> dict[str, Any]:
    exported_at = _iso(now or datetime.now(timezone.utc))
    origin = store_origin(storage_dir)
    raw_store, canonical_store = _load(storage_dir)
    raw_by_id = {record.id: record for record in raw_store.records}
    identities = {record.id: _identity(record, origin) for record in canonical_store.records}

    superseded_by_successor: dict[str, list[str]] = {}
    for record in canonical_store.records:
        if record.superseded_by and OMP_META_KEY not in record.metadata:
            superseded_by_successor.setdefault(record.superseded_by, []).append(record.id)

    memories = []
    for record in canonical_store.records:
        links = [_link(identities[old], origin) for old in superseded_by_successor.get(record.id, [])]
        memories.append(
            _export_record(record, raw_by_id.get(record.raw_source_id), links, identities, origin, exported_at)
        )
    memories.extend(export_maps(AgentMapStore(storage_dir), origin, PROTOCOL_VERSION))
    used_raw_ids = {record.raw_source_id for record in canonical_store.records}
    raw_log = [
        record.metadata.get(RAW_LOG_META_KEY) or record.model_dump(mode="json")
        for record in raw_store.records
        if record.id not in used_raw_ids
    ]
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "profiles": ["minimal"],
        "origin": origin,
        "exported_at": exported_at,
        "selection": "snapshot",
        "intent": "copy",
        "media_types": sorted({obj["media_type"] for obj in memories if isinstance(obj.get("media_type"), str)}),
        "skink.raw_log": raw_log,
        "skink.pending_consolidation_ids": list(canonical_store.pending_consolidation_ids),
    }
    return {"manifest": manifest, "memories": memories}


def _identity(record: CanonicalMemoryRecord, local_origin: str) -> tuple[str, str]:
    imported = record.metadata.get(OMP_META_KEY)
    if imported is None:
        return (local_origin, record.id)
    return (imported["origin"], imported["object"]["identifier"])


def _link(identity: tuple[str, str], local_origin: str) -> dict[str, str]:
    link = {"target": identity[1], "rel": "supersedes"}
    if identity[0] != local_origin:
        link["origin"] = identity[0]
    return link


def _export_record(
    record: CanonicalMemoryRecord,
    raw: RawMemoryRecord | None,
    links: list[dict[str, str]],
    identities: dict[str, tuple[str, str]],
    origin: str,
    exported_at: str,
) -> dict[str, Any]:
    imported = record.metadata.get(OMP_META_KEY)
    if imported is not None:
        obj = {**imported["object"], "body": record.content}
        if imported["origin"] != origin:
            obj["origin"] = imported["origin"]
        if record.status != imported.get("imported_status", "active"):
            obj[LOCAL_STATE_KEY] = _local_state(record, identities)
        if links:
            obj["links"] = [*(obj.get("links") or []), *({**link, "origin": origin} for link in links)]
        return obj

    provenance = record.metadata.get(PROVENANCE_META_KEY) or {}
    obj: dict[str, Any] = {
        "identifier": record.id,
        "protocol_version": PROTOCOL_VERSION,
        "media_type": "text/plain",
        "created_at": provenance.get("at") or exported_at,
        "body": record.content,
    }
    if record.status == "deleted":
        obj["valid_until"] = _iso_from_timestamp(record.deleted_at)
    if links:
        obj["links"] = links
    obj["skink.provenance"] = provenance or None
    obj["skink.milamem"] = {
        "canonical": record.model_dump(mode="json", exclude={"content"}),
        "raw": raw.model_dump(mode="json") if raw is not None else None,
    }
    return obj


def _local_state(record: CanonicalMemoryRecord, identities: dict[str, tuple[str, str]]) -> dict[str, Any]:
    """What happened here to an imported memory, so a later import of this
    export retires it again. It can only ever retire the memory it's on."""
    state: dict[str, Any] = {"status": record.status}
    if record.deleted_at is not None:
        state["deleted_at"] = _iso_from_timestamp(record.deleted_at)
    successor = identities.get(record.superseded_by or "")
    if successor is not None:
        state["superseded_by"] = {"origin": successor[0], "identifier": successor[1]}
    return state


def import_bundle(
    bundle: Any,
    storage_dir: Path,
    *,
    embedding: str = DEFAULT_EMBEDDING,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Imports an OMP bundle into a MilaMem store and returns a receipt: one
    entry per memory with `outcome` accepted, unchanged, conflict, rejected,
    omitted (forgotten at its origin) or forgotten. Raises BundleError,
    changing nothing, if the bundle as a whole is malformed."""
    if not isinstance(bundle, dict):
        raise BundleError("a bundle is a JSON object with `manifest` and `memories`")
    if "manifest" not in bundle or "memories" not in bundle:
        raise BundleError("a bundle needs both `manifest` and `memories`")
    manifest = bundle["manifest"]
    memories = bundle["memories"]
    if not isinstance(manifest, dict):
        raise BundleError("`manifest` must be an object")
    if not isinstance(memories, list):
        raise BundleError("`memories` must be a list")
    bundle_origin = manifest.get("origin")
    if bundle_origin is not None and not isinstance(bundle_origin, str):
        raise BundleError("the manifest's `origin` must be a string")
    raw_log = manifest.get("skink.raw_log", [])
    if not isinstance(raw_log, list):
        raise BundleError("`skink.raw_log` must be a list")

    now = now or datetime.now(timezone.utc)
    local_origin = store_origin(storage_dir)
    raw_store, canonical_store = _load(storage_dir)
    map_store = AgentMapStore(storage_dir)
    restoring_into_empty_store = not canonical_store.records and not map_store.records()
    importer = _Importer(raw_store, canonical_store, local_origin, now)

    receipt: list[dict[str, Any] | None] = [
        None if is_map_object(obj) else importer.import_object(obj, bundle_origin) for obj in memories
    ]
    map_receipt = import_maps(
        [(index, obj) for index, obj in enumerate(memories) if receipt[index] is None],
        bundle_origin,
        map_store,
        local_origin=local_origin,
        restoring_into_empty_store=restoring_into_empty_store,
        now=now,
    )
    receipt = [entry if entry is not None else map_receipt[index] for index, entry in enumerate(receipt)]
    importer.apply_supersession()
    importer.record_imported_status()
    importer.queue_for_consolidation()
    importer.import_raw_log(raw_log, bundle_origin)

    save_raw_store(str(storage_dir / "raw.json"), raw_store)
    save_canonical_store(str(storage_dir / "canonical.json"), canonical_store)
    for content in importer.forgotten_contents:
        _purge_embedding_cache(storage_dir, content, canonical_store)
    if any(record.content for record in importer.created):
        _warm_recall(storage_dir, embedding)
    return receipt


class _Importer:
    def __init__(self, raw_store, canonical_store, local_origin: str, now: datetime):
        self.raw_store = raw_store
        self.canonical_store = canonical_store
        self.local_origin = local_origin
        self.now = now
        self.provenance = import_provenance()
        self.created: list[CanonicalMemoryRecord] = []
        self.forgotten_contents: list[str] = []
        self.by_identity: dict[tuple[str, str], int] = {
            _identity(record, local_origin): index for index, record in enumerate(canonical_store.records)
        }
        self.restoring_into_empty_store = not canonical_store.records
        self.sequence = max(
            [r.sequence for r in raw_store.records] + [r.sequence for r in canonical_store.records], default=0
        )

    def import_object(self, obj: Any, bundle_origin: str | None) -> dict[str, Any]:
        if not isinstance(obj, dict) or not isinstance(obj.get("identifier"), str):
            return {"outcome": "rejected", "reason": "not a memory object with a string identifier"}
        origin = obj.get("origin", bundle_origin)
        entry = {"identifier": obj["identifier"], "origin": origin}
        if not isinstance(origin, str):
            return {**entry, "outcome": "rejected", "reason": "no origin in the manifest or the memory"}
        reason = _malformed(obj)
        if reason is not None:
            return {**entry, "outcome": "rejected", "reason": reason}

        key = (origin, obj["identifier"])
        existing_index = self.by_identity.get(key)
        if origin == self.local_origin and existing_index is None and not self.restoring_into_empty_store:
            return {**entry, "outcome": "rejected", "reason": "claims to come from this store, which never made it"}
        if obj.get("tombstone") is True:
            return {**entry, **self._import_tombstone(obj, key, existing_index)}

        reason = _unsupported(obj)
        if reason is not None:
            return {**entry, "outcome": "rejected", "reason": reason}
        if existing_index is not None:
            existing = self.canonical_store.records[existing_index]
            if _is_tombstone(existing):
                return {**entry, "outcome": "omitted", "reason": "forgotten at its origin"}
            if existing.content == obj["body"]:
                return {**entry, "outcome": "unchanged", "local_id": existing.id}
            return {**entry, "outcome": "conflict", "reason": "same identity, different content", "local_id": existing.id}

        status, deleted_at = self._own_status(obj)
        record = self._create(obj, origin, content=obj["body"], status=status, deleted_at=deleted_at)
        return {**entry, "outcome": "accepted", "local_id": record.id}

    def _own_status(self, obj: dict[str, Any]) -> tuple[str, float | None]:
        """The status a memory declares for itself: retired locally where it
        came from, retired in the Skink store it came from, or past its
        `valid_until`."""
        local = obj.get(LOCAL_STATE_KEY)
        if isinstance(local, dict) and local.get("status") in RETIRED_STATUSES:
            return local["status"], _parse_timestamp(local.get("deleted_at"))
        canonical = (obj.get("skink.milamem") or {}).get("canonical") if isinstance(obj.get("skink.milamem"), dict) else None
        if isinstance(canonical, dict) and canonical.get("status") in RETIRED_STATUSES:
            deleted_at = canonical.get("deleted_at")
            valid = isinstance(deleted_at, (int, float)) and not isinstance(deleted_at, bool)
            return canonical["status"], deleted_at if valid else None
        valid_until = _parse_timestamp(obj.get("valid_until"))
        if valid_until is not None and valid_until <= self.now.timestamp():
            return "deleted", valid_until
        return "active", None

    def _import_tombstone(self, obj, key, existing_index) -> dict[str, Any]:
        if key[0] == self.local_origin:
            return {"outcome": "rejected", "reason": "a tombstone can't forget a memory this store made"}
        envelope = self._envelope(obj)
        forgotten_at = _parse_timestamp(obj.get("forgotten_at")) or self.now.timestamp()
        if existing_index is None:
            self._create(obj, key[0], content="", status="deleted", deleted_at=forgotten_at, envelope=envelope)
            return {"outcome": "accepted"}

        existing = self.canonical_store.records[existing_index]
        forgotten_content = existing.content
        if forgotten_content:
            self.forgotten_contents.append(forgotten_content)
        metadata = {**existing.metadata, OMP_META_KEY: {"origin": key[0], "object": envelope, "imported_status": "deleted"}}
        forgotten = {"content": "", "status": "deleted", "deleted_at": forgotten_at, "metadata": metadata}
        self.canonical_store.records[existing_index] = existing.model_copy(update=forgotten)
        for index, raw in enumerate(self.raw_store.records):
            if raw.id == existing.raw_source_id:
                self.raw_store.records[index] = raw.model_copy(update=forgotten)
            elif (
                forgotten_content
                and raw.content == forgotten_content
                and raw.metadata.get(RAW_LOG_ORIGIN_META_KEY) == key[0]
            ):
                self.raw_store.records[index] = raw.model_copy(
                    update={"content": "", "metadata": {"record_type": "delete_request", RAW_LOG_ORIGIN_META_KEY: key[0]}}
                )
        return {"outcome": "forgotten", "local_id": existing.id}

    def _envelope(self, obj: dict[str, Any]) -> dict[str, Any]:
        return import_envelope(obj, self.local_origin, self.now)

    def _create(
        self,
        obj: dict[str, Any],
        origin: str,
        *,
        content: str,
        status: str,
        deleted_at: float | None,
        envelope: dict[str, Any] | None = None,
    ) -> CanonicalMemoryRecord:
        metadata = {
            PROVENANCE_META_KEY: self.provenance,
            OMP_META_KEY: {"origin": origin, "object": envelope or self._envelope(obj)},
        }
        taken = {record.id for record in self.canonical_store.records}
        record_id = obj["identifier"] if obj["identifier"] not in taken else f"canonical:{uuid.uuid4().hex}"
        raw_id = uuid.uuid4().hex
        sequence = self._next_sequence()
        self.raw_store.records.append(
            RawMemoryRecord(id=raw_id, content=content, metadata=metadata, sequence=sequence, status=status, deleted_at=deleted_at)
        )
        record = CanonicalMemoryRecord(
            id=record_id,
            raw_source_id=raw_id,
            content=content,
            metadata=metadata,
            sequence=sequence,
            provenance=CanonicalMemoryProvenance(raw_record_id=raw_id),
            status=status,
            deleted_at=deleted_at,
        )
        self.canonical_store.records.append(record)
        self.by_identity[(origin, obj["identifier"])] = len(self.canonical_store.records) - 1
        self.created.append(record)
        return record

    def apply_supersession(self) -> None:
        """Links among memories this import created. A `supersedes` link
        retires its target only when both come from the same origin, so a
        bundle can't retire memories already here or another origin's."""
        created_ids = {record.id for record in self.created}
        created_indices = {
            index for index, record in enumerate(self.canonical_store.records) if record.id in created_ids
        }
        for index in sorted(created_indices):
            record = self.canonical_store.records[index]
            imported = record.metadata[OMP_META_KEY]
            origin, obj = imported["origin"], imported["object"]
            for link in obj.get("links") or []:
                if link.get("rel") == "supersedes" and link.get("origin", origin) == origin:
                    self._retire(created_indices, (origin, link.get("target")), record.id)
            local = obj.get(LOCAL_STATE_KEY)
            successor = local.get("superseded_by") if isinstance(local, dict) else None
            if isinstance(successor, dict):
                successor_index = self.by_identity.get((successor.get("origin"), successor.get("identifier")))
                if successor_index is not None and record.status == "superseded":
                    self.canonical_store.records[index] = record.model_copy(
                        update={"superseded_by": self.canonical_store.records[successor_index].id}
                    )

    def _retire(self, created_indices: set[int], target_key: tuple[str, Any], successor_id: str) -> None:
        index = self.by_identity.get(target_key)
        if index is None or index not in created_indices:
            return
        target = self.canonical_store.records[index]
        if target.status == "active":
            self.canonical_store.records[index] = target.model_copy(
                update={"status": "superseded", "superseded_by": successor_id}
            )

    def record_imported_status(self) -> None:
        """Remembers each created memory's status as imported, so an export
        can tell a later local delete or supersession from it."""
        created_ids = {record.id for record in self.created}
        for index, record in enumerate(self.canonical_store.records):
            if record.id in created_ids:
                imported = {**record.metadata[OMP_META_KEY], "imported_status": record.status}
                self.canonical_store.records[index] = record.model_copy(
                    update={"metadata": {**record.metadata, OMP_META_KEY: imported}}
                )

    def queue_for_consolidation(self) -> None:
        pending = self.canonical_store.pending_consolidation_ids
        for record in self.created:
            if record.content and record.id not in pending:
                pending.append(record.id)

    def import_raw_log(self, raw_log: list[Any], bundle_origin: str | None) -> None:
        """Delete requests from a Skink bundle's raw log, kept as inert
        records so a later export carries them again."""
        known = {record.id for record in self.raw_store.records}
        for item in raw_log:
            if not isinstance(item, dict) or not isinstance(item.get("metadata"), dict):
                continue
            if item["metadata"].get("record_type") != "delete_request":
                continue
            if not isinstance(item.get("id"), str) or not isinstance(item.get("content"), str) or item["id"] in known:
                continue
            self.raw_store.records.append(
                RawMemoryRecord(
                    id=item["id"],
                    content=item["content"],
                    metadata={"record_type": "delete_request", RAW_LOG_META_KEY: item, RAW_LOG_ORIGIN_META_KEY: bundle_origin},
                    sequence=self._next_sequence(),
                )
            )
            known.add(item["id"])

    def _next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence


def _malformed(obj: dict[str, Any]) -> str | None:
    provenance = obj.get("provenance")
    if provenance is not None and not (isinstance(provenance, list) and all(isinstance(e, dict) for e in provenance)):
        return "`provenance` must be a list of objects"
    links = obj.get("links")
    if links is not None and not (
        isinstance(links, list) and all(isinstance(l, dict) and isinstance(l.get("target"), str) for l in links)
    ):
        return "`links` must be a list of objects with a string `target`"
    for field in ("valid_until", "forgotten_at", "created_at"):
        if field in obj and _parse_timestamp(obj[field]) is None:
            return f"`{field}` isn't an ISO 8601 time"
    local = obj.get(LOCAL_STATE_KEY)
    if local is not None:
        if not isinstance(local, dict) or local.get("status") not in ("active", *RETIRED_STATUSES):
            return f"`{LOCAL_STATE_KEY}` must be an object with a status of active, deleted or superseded"
        if "deleted_at" in local and _parse_timestamp(local["deleted_at"]) is None:
            return f"`{LOCAL_STATE_KEY}.deleted_at` isn't an ISO 8601 time"
    if obj.get("tombstone") is True:
        return None
    if not isinstance(obj.get("media_type"), str):
        return "`media_type` is required"
    if not isinstance(obj.get("body"), str):
        return "`body` must be a string"
    return None


def _unsupported(obj: dict[str, Any]) -> str | None:
    media_type = obj["media_type"].split(";")[0].strip().lower()
    if media_type not in TEXT_MEDIA_TYPES:
        return f"media type {obj['media_type']!r} isn't supported; Skink recalls text/plain and text/markdown only"
    if len(obj["body"]) > MAX_BODY_CHARS:
        return f"body is {len(obj['body'])} characters; Skink's limit is {MAX_BODY_CHARS}"
    return None


def _is_tombstone(record: CanonicalMemoryRecord) -> bool:
    imported = record.metadata.get(OMP_META_KEY)
    return imported is not None and imported["object"].get("tombstone") is True


def _purge_embedding_cache(storage_dir: Path, content: str, canonical_store) -> None:
    if any(record.content == content for record in canonical_store.records):
        return
    path = storage_dir / "canonical.embeddings.json"
    if not path.exists():
        return
    cache = json.loads(path.read_text(encoding="utf-8"))
    kept = {key: vector for key, vector in cache.items() if json.loads(key).get("content") != content}
    path.write_text(json.dumps(kept), encoding="utf-8")


def _warm_recall(storage_dir: Path, embedding: str) -> None:
    """Embeds the imported memories now, so the first turn's recall doesn't
    pay for them against the 2.5-second deadline."""
    memory = build_memory_system("milamem", storage_dir=storage_dir, llm="none", embedding=embedding)
    memory.recall(query="warm up imported memories", top_k=1)


def _load(storage_dir: Path):
    return (
        load_raw_store(str(storage_dir / "raw.json"), schema_version=STORE_SCHEMA_VERSION),
        load_canonical_store(str(storage_dir / "canonical.json"), schema_version=STORE_SCHEMA_VERSION),
    )


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _iso_from_timestamp(timestamp: float | None) -> str:
    return _iso(datetime.fromtimestamp(timestamp or 0, timezone.utc))


def _parse_timestamp(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()
