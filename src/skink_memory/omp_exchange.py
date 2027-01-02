"""Lossless export and import of a MilaMem store as Open Memory Protocol
exports (SPEC.md v0.6.1). CLI-only, never an MCP tool.

Export reads MilaMem's raw and canonical stores directly, so it carries
everything recall can't reach: deleted and superseded records, lineage and
the delete requests in the raw log. A Skink delete is an invalidation
(`valid_until`), never an OMP forget, so deleted memories keep their content.

Every exported memory has an RFC 9562 `identifier` and a `rev`. A MilaMem
record is one revision: its `rev` is a hash over its identifier and text, so
it's the same in every export. An imported memory keeps the `rev` it came
with, or gets one minted the same way (SPEC 3.3.1).

Import never trusts what an export claims about itself. Every imported
memory is recalled with `source: "import"`; the object as it arrived is kept
under `skink/omp` so it re-exports unchanged, unknown fields included. An
export can retire its own memories, never ones already here or from another
origin. Revisions of one memory are ordered by their `supersedes` links and
`ancestors`; concurrent revisions are both kept, as SPEC 3.3.1 requires.

Tombstones are sealed, never erased. A revision a tombstone covers keeps its
text on disk, but it's deleted for recall, never exported, and an older copy
can't bring it back; the export carries the tombstone instead (SPEC 3.3.4).
The message it was written from is left out of the other memories' exports too.

Learned agent maps travel in the same export (omp_maps.py)."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from skink_memory.engine.design.storage_type.canonical_projection import (
    CanonicalMemoryProvenance,
    CanonicalMemoryRecord,
)
from skink_memory.engine.design.storage_type.raw_records import RawMemoryRecord
from skink_memory.engine.design.storage_type.repository import (
    load_canonical_store,
    load_raw_store,
    save_canonical_store,
    save_raw_store,
)
from skink_memory.engine.forgotten import FORGOTTEN_META_KEY, MATCHED_FORGET, is_list_receipt, is_marked, is_request
from skink_memory.engine.ai_history import history_in
from skink_memory.engine.keep import DERIVED_FROM_META_KEY, SOURCES_META_KEY
from skink_memory.engine.same_thing import NEWS_ABOUT_META_KEY

from skink_memory.agent_maps import AgentMapStore, SiteToolStore
from skink_memory.backends import DEFAULT_EMBEDDING, build_memory_system
from skink_memory.omp_maps import export_maps, import_envelope, import_maps, is_map_object
from skink_memory.private_files import write_private
from skink_memory.provenance import PROVENANCE_META_KEY, import_provenance

PROTOCOL_VERSION = "0.6.1"
OMP_META_KEY = "skink/omp"
RAW_LOG_META_KEY = "skink/omp_raw"
RAW_LOG_ORIGIN_META_KEY = "skink/omp_raw_origin"
RAW_LOG_SEALED_META_KEY = "skink/omp_raw_sealed"
REVISION_META_KEY = "skink/omp_revision"
FIELDS_META_KEY = "skink/omp_fields"
TOMBSTONES_META_KEY = "skink/omp_tombstones"
LOCAL_STATE_KEY = "skink.local"
# The mark of a memory the user asked to forget (engine/forgotten.py).
FORGOTTEN_KEY = "skink.forgotten"
# What the engine holds beside a memory's words, with the message it came from.
ENGINE_KEY = "skink.milamem"
# In there, or on a raw log entry: that message may hold what was forgotten.
CONTAINS_KEY = "source_contains"
CHANGED = "forgotten_or_changed"
ORIGIN_FILE = "skink-origin"
TEXT_MEDIA_TYPES = ("text/plain", "text/markdown")
MAX_BODY_CHARS = 4000
STORE_SCHEMA_VERSION = 1
RETIRED_STATUSES = ("deleted", "superseded")
TOMBSTONE_FIELDS = ("identifier", "rev", "origin", "checksum", "forgotten_at", "reason", "provenance")
TOMBSTONE_REASONS = ("user_request", "legal", "retention_expiry", "error")
# Names identifiers for MilaMem records whose id isn't a UUID, stably.
IDENTIFIER_NAMESPACE = uuid.UUID("5c1b7a4e-8f0d-4d6a-9b3e-2a7c1f4e9d10")


class BundleError(ValueError):
    """The export as a whole isn't an OMP export; nothing was imported."""


def store_origin(storage_dir: Path) -> str:
    """The OMP `origin` of this store, generated once and kept with it."""
    path = storage_dir / ORIGIN_FILE
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    origin = f"skink:{uuid.uuid4()}"
    write_private(path, origin + "\n")
    return origin


def known_origin(storage_dir: Path) -> str:
    """`store_origin`, without naming a store that has none yet."""
    path = storage_dir / ORIGIN_FILE
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def omp_identifier(record_id: str) -> str:
    """MilaMem mints `uuid4().hex`; OMP wants the lowercase RFC 9562 form."""
    try:
        return str(uuid.UUID(record_id))
    except ValueError:
        return str(uuid.uuid5(IDENTIFIER_NAMESPACE, record_id))


def mint_rev(identifier: str, parents: list[str], body: str) -> str:
    """A hash over the revision and its parents (SPEC 3.3.1)."""
    return hashlib.sha256("\n".join([identifier, *sorted(parents), body]).encode()).hexdigest()[:16]


def _parents(obj: dict[str, Any]) -> list[str]:
    return [
        link["rev"]
        for link in obj.get("links") or []
        if isinstance(link, dict)
        and link.get("rel") == "supersedes"
        and link.get("target") == obj.get("identifier")
        and isinstance(link.get("rev"), str)
    ]


def _older_revs(obj: dict[str, Any]) -> set[str]:
    ancestors = obj.get("ancestors")
    return {*_parents(obj), *(a for a in ancestors if isinstance(a, str))} if isinstance(ancestors, list) else set(_parents(obj))


def _identity(record: CanonicalMemoryRecord, local_origin: str) -> tuple[str, str, str]:
    """(origin, identifier, rev) of the revision a record holds. A revision
    written through the runtime (omp_runtime.py) names its memory and parents."""
    revision = record.metadata.get(REVISION_META_KEY)
    if revision is not None:
        return (revision["origin"], revision["identifier"], mint_rev(revision["identifier"], revision["parents"], record.content))
    imported = record.metadata.get(OMP_META_KEY)
    if imported is None:
        identifier = omp_identifier(record.id)
        return (local_origin, identifier, mint_rev(identifier, [], record.content))
    obj = imported["object"]
    rev = obj.get("rev") or mint_rev(obj["identifier"], _parents(obj), record.content)
    return (imported["origin"], obj["identifier"], rev)


def _is_placeholder(record: CanonicalMemoryRecord) -> bool:
    """A record that only holds tombstones for a memory never held here."""
    imported = record.metadata.get(OMP_META_KEY)
    return imported is not None and (imported.get("placeholder") is True or imported["object"].get("tombstone") is True)


def _tombstones_of(record: CanonicalMemoryRecord) -> list[dict[str, Any]]:
    """Tombstones held on a record: imported ones, and this store's own
    forgets (omp_runtime.py)."""
    tombstones = list(record.metadata.get(TOMBSTONES_META_KEY) or [])
    imported = record.metadata.get(OMP_META_KEY)
    if imported is None:
        return tombstones
    tombstones += imported.get("tombstones") or []
    if imported["object"].get("tombstone") is True:
        tombstones.append(_legacy_tombstone(imported["object"], imported["origin"]))
    return tombstones


def _legacy_tombstone(obj: dict[str, Any], origin: str) -> dict[str, Any]:
    """A v0.6 `tombstone: true` object as a v0.6.1 tombstone record, minus
    this store's own import trace and anything taken from content."""
    tombstone = {key: obj[key] for key in TOMBSTONE_FIELDS if key in obj}
    tombstone["origin"] = origin
    provenance = [e for e in tombstone.get("provenance") or [] if isinstance(e, dict) and e.get("contribution") != "imported"]
    if provenance:
        tombstone["provenance"] = provenance
    else:
        tombstone.pop("provenance", None)
    return tombstone


def _covers(tombstones: list[dict[str, Any]], rev: str) -> bool:
    return any(t.get("rev") in (None, rev) for t in tombstones)


def _tombstone_index(records: list[CanonicalMemoryRecord], local_origin: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        tombstones = _tombstones_of(record)
        if tombstones:
            origin, identifier, _ = _identity(record, local_origin)
            index.setdefault((origin, identifier), []).extend(tombstones)
    return index


def _sealed(record: CanonicalMemoryRecord, local_origin: str, tombstones: dict[tuple[str, str], list[dict[str, Any]]]) -> bool:
    origin, identifier, rev = _identity(record, local_origin)
    return not _is_placeholder(record) and _covers(tombstones.get((origin, identifier), []), rev)


# One message can become several memories, and each carries it whole. Nothing
# says which of its words a sealed memory was about, so it goes with none of them.


def _said_in(canonical: Any, raw: Any) -> set[str]:
    """The messages a memory was written from, as the engine holds them."""
    metadata = canonical.get("metadata") if isinstance(canonical, dict) else None
    source = metadata.get(DERIVED_FROM_META_KEY) if isinstance(metadata, dict) else None
    texts = [held.get("content") for held in (source, raw) if isinstance(held, dict)]
    return {text for text in texts if isinstance(text, str)}


def _messages(obj: dict[str, Any]) -> set[str]:
    held = obj.get(ENGINE_KEY)
    return _said_in(held.get("canonical"), held.get("raw")) if isinstance(held, dict) else set()


def without_message(obj: dict[str, Any], origin: str, messages: set[tuple[str, str]], why: str = "sealed") -> dict[str, Any]:
    """The memory object, less its message if that is one of `messages`."""
    if not any((origin, text) in messages for text in _messages(obj)):
        return obj
    held = {**obj[ENGINE_KEY], "raw": None, "source_left_out": why}
    held.pop(CONTAINS_KEY, None)
    canonical = held.get("canonical")
    if isinstance(canonical, dict) and isinstance(canonical.get("metadata"), dict):
        metadata = {k: v for k, v in canonical["metadata"].items() if k != DERIVED_FROM_META_KEY}
        held["canonical"] = {**canonical, "metadata": metadata}
    return {**obj, ENGINE_KEY: held}


def _with_changed_mark(obj: dict[str, Any], origin: str, changed: set[tuple[str, str]]) -> dict[str, Any]:
    """Forget can be undone, so the message stays, and says what it may hold."""
    if not any((origin, text) in changed for text in _messages(obj)):
        return obj
    return {**obj, ENGINE_KEY: {**obj[ENGINE_KEY], CONTAINS_KEY: CHANGED}}


def _shared_sources(obj: dict[str, Any]) -> set[tuple[str, str]]:
    held = obj.get(ENGINE_KEY)
    refs = held.get("shared_source") if isinstance(held, dict) else None
    if not isinstance(refs, list):
        return set()
    return {
        (ref["origin"], ref["raw_id"]) for ref in refs
        if isinstance(ref, dict) and isinstance(ref.get("origin"), str) and isinstance(ref.get("raw_id"), str)
    }


def _with_shared_sources(obj: dict[str, Any], refs: set[tuple[str, str]]) -> dict[str, Any]:
    held = obj.get(ENGINE_KEY)
    links = [{"origin": origin, "raw_id": raw_id} for origin, raw_id in sorted(_shared_sources(obj) | refs)]
    return {**obj, ENGINE_KEY: {**(held if isinstance(held, dict) else {}), "shared_source": links}}


def _shared_messages(records, refs: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Resolve links only against imported envelopes, never local records."""
    found = set()
    if not refs:
        return found
    for record in records:
        imported = record.metadata.get(OMP_META_KEY)
        if not imported:
            continue
        obj, origin = imported["object"], imported["origin"]
        held = obj.get(ENGINE_KEY)
        raw = held.get("raw") if isinstance(held, dict) else None
        if isinstance(raw, dict) and isinstance(raw.get("id"), str) and (origin, raw["id"]) in refs:
            found |= {(origin, text) for text in _messages(obj)}
    return found


class Withheld(NamedTuple):
    """Messages as (origin, text). With the origin, because another store's
    tombstone doesn't reach ours."""

    sealed: set[tuple[str, str]]  # a sealed memory came from it
    changed: set[tuple[str, str]]  # a forgotten, edited or deleted one did


def _sources(metadata: Any) -> list[str]:
    noted = metadata.get(SOURCES_META_KEY) if isinstance(metadata, dict) else None
    return [raw_id for raw_id in noted if isinstance(raw_id, str)] if isinstance(noted, list) else []


def _folded(records: list[CanonicalMemoryRecord]) -> dict[str, list[CanonicalMemoryRecord]]:
    """The other wordings each memory took the place of, by its id."""
    found: dict[str, list[CanonicalMemoryRecord]] = {}
    for record in records:
        if record.superseded_by and record.consolidation_reason == "deduplicated":
            found.setdefault(record.superseded_by, []).append(record)
    return found


def _wordings(record: CanonicalMemoryRecord, folded: dict[str, list[CanonicalMemoryRecord]]) -> list[CanonicalMemoryRecord]:
    """The memory, and all it took the place of because they said the same."""
    found, ids = [record], {record.id}
    for wording in found:
        for other in folded.get(wording.id, []):
            if other.id not in ids:
                ids.add(other.id)
                found.append(other)
    return found


def _replaced_revisions(records: list[CanonicalMemoryRecord], local_origin: str) -> set[tuple[str, str, str]]:
    """Identities of the revisions that an edit replaced, here or elsewhere."""
    found = set()
    for record in records:
        origin, identifier, _ = _identity(record, local_origin)
        revision = record.metadata.get(REVISION_META_KEY)
        imported = record.metadata.get(OMP_META_KEY)
        older = revision["parents"] if revision is not None else _older_revs(imported["object"]) if imported else ()
        found |= {(origin, identifier, rev) for rev in older}
    return found


def _unnoted(record: CanonicalMemoryRecord, raw_by_id: dict[str, RawMemoryRecord], local_origin: str) -> set[tuple[str, str]]:
    """The memory's message, if it was saved before a repeat was noted: it can
    hold another memory's words without anything saying so."""
    found = set()
    if record.raw_source_id not in _sources(record.metadata):
        raw = raw_by_id.get(record.raw_source_id)
        texts = _said_in({"metadata": record.metadata}, {"content": raw.content} if raw is not None else None)
        found |= {(local_origin, text) for text in texts if text != record.content}
    imported = record.metadata.get(OMP_META_KEY)
    if imported is not None:
        obj = imported["object"]
        held = obj.get(ENGINE_KEY)
        raw, canonical = (held.get("raw"), held.get("canonical")) if isinstance(held, dict) else (None, None)
        raw_id = raw.get("id") if isinstance(raw, dict) else None
        if raw_id not in _sources(canonical.get("metadata") if isinstance(canonical, dict) else None):
            found |= {(imported["origin"], text) for text in _messages(obj) if text != obj.get("body")}
    return found


def _held_canonical(record: CanonicalMemoryRecord) -> tuple[str, dict[str, Any]] | None:
    """An imported memory's origin, and its record as that store held it."""
    imported = record.metadata.get(OMP_META_KEY) or {}
    held = (imported.get("object") or {}).get(ENGINE_KEY)
    canonical = held.get("canonical") if isinstance(held, dict) else None
    return (imported["origin"], canonical) if isinstance(canonical, dict) else None


def _names(record: CanonicalMemoryRecord, local_origin: str) -> set[tuple[str, str]]:
    """(origin, record id) a request can know the memory by."""
    found, held = {(local_origin, record.id)}, _held_canonical(record)
    if held is not None and isinstance(held[1].get("id"), str):
        found.add((held[0], held[1]["id"]))
    return found


def _asks_about(record: CanonicalMemoryRecord, local_origin: str) -> set[tuple[str, str]]:
    """The memories a request to forget names, as in `_names`."""
    held = _held_canonical(record)
    found = set()
    for origin, metadata in ((local_origin, record.metadata), *([(held[0], held[1].get("metadata"))] if held else [])):
        about = metadata.get(NEWS_ABOUT_META_KEY) if isinstance(metadata, dict) else None
        found |= {(origin, i) for i in about if isinstance(i, str)} if isinstance(about, list) else set()
    return found


def withheld_messages(raw_store, canonical_store, local_origin: str) -> Withheld:
    """The messages that hold the words of a memory that is sealed, or that the
    person forgot, edited or deleted. Nothing says which of their words."""
    records = canonical_store.records
    raw_by_id = {record.id: record for record in raw_store.records}
    tombstones = _tombstone_index(records, local_origin)
    folded = _folded(records)
    replaced = _replaced_revisions(records, local_origin)
    sealed, changed = set(), set()
    sealed_refs, changed_refs = set(), set()
    # Where a seal may reach a message that nothing was noted about.
    sealed_origins = set()
    sealed_names, changed_names = set(), set()

    def came_from(record: CanonicalMemoryRecord) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        found, refs = {(_identity(record, local_origin)[0], record.content)}, set()
        for wording in _wordings(record, folded):
            origin = _identity(wording, local_origin)[0]
            raw = raw_by_id.get(wording.raw_source_id)
            # A message typed here can repeat an imported fact. It has local
            # siblings even though the fact is foreign.
            here = _said_in({"metadata": wording.metadata}, None)
            here |= {raw_by_id[i].content for i in _sources(wording.metadata) if i in raw_by_id and i != wording.raw_source_id}
            found |= {(local_origin, text) for text in here}
            obj = (wording.metadata.get(OMP_META_KEY) or {}).get("object") or {}
            texts = here | _messages(obj) | ({raw.content} if raw is not None else set())
            found |= {(origin, text) for text in texts}
            refs |= _shared_sources(obj)
        return found, refs

    for record in records:
        imported = record.metadata.get(OMP_META_KEY) or {}
        sealed_refs.update(tuple(ref) for ref in imported.get("omitted_sources", []))
        origin, identifier, rev = _identity(record, local_origin)
        if _tombstones_of(record):
            sealed_origins.add(origin)
        if record.metadata.get(TOMBSTONES_META_KEY):
            sealed_origins.add(local_origin)
        if _is_placeholder(record):
            continue
        obj = imported.get("object") or {}
        if isinstance(obj.get(ENGINE_KEY), dict) and CONTAINS_KEY in obj[ENGINE_KEY]:
            changed |= {(origin, text) for text in _messages(obj)}
        if _sealed(record, local_origin, tombstones):
            texts, refs = came_from(record)
            sealed |= texts
            sealed_refs |= refs
            sealed_names |= set().union(*(_names(w, local_origin) for w in _wordings(record, folded)))
        elif is_marked(record) or (
            not is_request(record) and (record.status == "deleted" or (origin, identifier, rev) in replaced)
        ):
            texts, refs = came_from(record)
            changed |= texts
            changed_refs |= refs
            changed_names |= set().union(*(_names(w, local_origin) for w in _wordings(record, folded)))
    # The message that asked to forget a memory names it, and can say something
    # else too. A request made in the list has no message.
    for record in records:
        if not is_request(record) or is_list_receipt(record):
            continue
        about = _asks_about(record, local_origin)
        # Sealed elsewhere, the memory itself may never have come here.
        if about & sealed_names or any((origin, omp_identifier(i)) in tombstones for origin, i in about):
            texts, refs = came_from(record)
            sealed |= texts
            sealed_refs |= refs
        elif about & changed_names:
            texts, refs = came_from(record)
            changed |= texts
            changed_refs |= refs
    sealed |= _shared_messages(records, sealed_refs)
    changed |= _shared_messages(records, changed_refs)

    if changed or sealed_origins:
        unnoted = set().union(*(_unnoted(record, raw_by_id, local_origin) for record in records))
        # A message nothing was kept from, such as a question, is in the raw log
        # alone, and nobody looked at which memories it names.
        used = {record.raw_source_id for record in records}
        noted = {raw_id for record in records for raw_id in _sources(record.metadata)}
        unnoted |= {
            (local_origin, raw.content) for raw in raw_store.records
            if raw.id not in used and raw.id not in noted and raw.metadata.get("record_type") != "delete_request"
        }
        sealed |= {message for message in unnoted if message[0] in sealed_origins}
        changed |= unnoted
    return Withheld(sealed, changed)


def _noted_sources(wordings: list[CanonicalMemoryRecord], raw_by_id: dict[str, RawMemoryRecord], local_origin: str) -> set[tuple[str, str]]:
    """(origin, raw id) of the messages a memory came from besides its own."""
    found = set()
    for record in wordings:
        imported = record.metadata.get(OMP_META_KEY)
        noted = {raw_id for raw_id in _sources(record.metadata) if raw_id in raw_by_id}
        if imported is None:
            noted.add(record.raw_source_id)
        else:
            noted.discard(record.raw_source_id)  # only holds the fact as it came
            found |= _shared_sources(imported["object"])
            held = imported["object"].get(ENGINE_KEY)
            raw = held.get("raw") if isinstance(held, dict) else None
            if isinstance(raw, dict) and isinstance(raw.get("id"), str):
                found.add((imported["origin"], raw["id"]))
        found |= {(local_origin, raw_id) for raw_id in noted}
    own = wordings[0]
    found.discard((local_origin, own.raw_source_id))
    held = ((own.metadata.get(OMP_META_KEY) or {}).get("object") or {}).get(ENGINE_KEY)
    if isinstance(held, dict) and isinstance(held.get("raw"), dict):
        found.discard((own.metadata[OMP_META_KEY]["origin"], held["raw"].get("id")))
    return found


# Export


def export_bundle(storage_dir: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """The store as an inline-form export (SPEC 4.1): manifest fields at the
    top level, then `tombstones`, then `memories`."""
    exported_at = _iso(now or datetime.now(timezone.utc))
    origin = store_origin(storage_dir)
    raw_store, canonical_store = _load(storage_dir)
    records = canonical_store.records
    raw_by_id = {record.id: record for record in raw_store.records}
    identities = {record.id: _identity(record, origin) for record in records}
    tombstones = _tombstone_index(records, origin)
    sealed = [record for record in records if _sealed(record, origin, tombstones)]

    superseded_by_successor: dict[str, list[str]] = {}
    for record in records:
        successor = identities.get(record.superseded_by or "")
        if successor and OMP_META_KEY not in record.metadata and successor[:2] != identities[record.id][:2]:
            superseded_by_successor.setdefault(record.superseded_by, []).append(record.id)

    parents_by_rev = {
        identities[record.id]: record.metadata[REVISION_META_KEY]["parents"]
        for record in records
        if REVISION_META_KEY in record.metadata
    }
    sealed_ids = {record.id for record in sealed}
    sealed_text, changed_text = withheld_messages(raw_store, canonical_store, origin)
    folded = _folded(records)
    # A fact deduplicated against an import still shares the new message
    # with local siblings. Link to their raw record, not a copy of its words.
    local_sources = {
        raw.content: raw.id for record in records
        if OMP_META_KEY not in record.metadata and record.id not in sealed_ids
        and (raw := raw_by_id.get(record.raw_source_id)) is not None
        and (origin, raw.content) not in sealed_text
    }
    memories = []
    for record in records:
        if _is_placeholder(record) or record.id in sealed_ids:
            continue
        links = [_link(identities[old], origin) for old in superseded_by_successor.get(record.id, [])]
        obj = _export_record(record, raw_by_id.get(record.raw_source_id), links, identities, origin, exported_at)
        if OMP_META_KEY in record.metadata:
            for text in _said_in({"metadata": record.metadata}, None):
                if text in local_sources:
                    obj = _with_shared_sources(obj, {(origin, local_sources[text])})
        if sources := _noted_sources(_wordings(record, folded), raw_by_id, origin):
            obj = _with_shared_sources(obj, sources)
        if identities[record.id] in parents_by_rev:
            obj["ancestors"] = _ancestors(identities[record.id], parents_by_rev)
        obj = without_message(obj, identities[record.id][0], sealed_text)
        memories.append(_with_changed_mark(obj, identities[record.id][0], changed_text))
    map_objects = [
        *export_maps(AgentMapStore(storage_dir), origin, PROTOCOL_VERSION),
        *export_maps(SiteToolStore(storage_dir), origin, PROTOCOL_VERSION),
    ]
    for obj in map_objects:
        obj.setdefault("rev", mint_rev(obj["identifier"], [], obj["body"]))
        memories.append(obj)

    used_raw_ids = {record.raw_source_id for record in records}
    raw_log = []
    for record in raw_store.records:
        source = record.metadata.get(RAW_LOG_ORIGIN_META_KEY) or origin
        if record.id in used_raw_ids or record.metadata.get(RAW_LOG_SEALED_META_KEY) or (source, record.content) in sealed_text:
            continue
        item = record.metadata.get(RAW_LOG_META_KEY) or record.model_dump(mode="json")
        # Delete requests travel through other stores. Keep their original
        # origin so they still match the memory after a second import.
        if record.metadata.get("record_type") == "delete_request":
            item = {**item, "origin": source}
        elif (source, record.content) in changed_text:
            item = {**item, CONTAINS_KEY: CHANGED}
        raw_log.append(item)

    revisions_per_memory: dict[tuple[str, str], int] = {}
    for obj in memories:
        key = (obj.get("origin", origin), obj["identifier"])
        revisions_per_memory[key] = revisions_per_memory.get(key, 0) + 1

    exported_tombstones: list[dict[str, Any]] = []
    for tombstone_list in tombstones.values():
        for tombstone in tombstone_list:
            entry = {k: v for k, v in tombstone.items() if not (k == "origin" and v == origin)}
            if entry not in exported_tombstones:
                exported_tombstones.append(entry)

    return {
        "protocol_version": PROTOCOL_VERSION,
        "profiles": ["minimal"],
        "origin": origin,
        "exported_at": exported_at,
        "selection": "history" if any(n > 1 for n in revisions_per_memory.values()) else "snapshot",
        "intent": "copy",
        "media_types": sorted({obj["media_type"] for obj in memories if isinstance(obj.get("media_type"), str)}),
        "skink.raw_log": raw_log,
        "skink.pending_consolidation_ids": list(canonical_store.pending_consolidation_ids),
        "tombstones": exported_tombstones,
        "memories": memories,
    }


def _ancestors(identity: tuple[str, str, str], parents_by_rev: dict[tuple[str, str, str], list[str]]) -> list[str]:
    """The revs reachable through `supersedes`, nearest first (RUNTIME 3.2)."""
    origin, identifier, _ = identity
    result: list[str] = []
    frontier = list(parents_by_rev[identity])
    while frontier:
        rev = frontier.pop(0)
        if rev in result:
            continue
        result.append(rev)
        frontier += parents_by_rev.get((origin, identifier, rev), [])
    return result


def _link(identity: tuple[str, str, str], local_origin: str) -> dict[str, str]:
    link = {"target": identity[1], "rel": "supersedes"}
    if identity[0] != local_origin:
        link["origin"] = identity[0]
    return link


def _export_record(
    record: CanonicalMemoryRecord,
    raw: RawMemoryRecord | None,
    links: list[dict[str, str]],
    identities: dict[str, tuple[str, str, str]],
    origin: str,
    exported_at: str,
) -> dict[str, Any]:
    imported = record.metadata.get(OMP_META_KEY)
    if imported is not None and REVISION_META_KEY not in record.metadata:
        obj = {**imported["object"], "body": record.content}
        obj.pop(FORGOTTEN_KEY, None)
        obj.update(_forgotten(record))
        obj.setdefault("rev", identities[record.id][2])
        if imported["origin"] != origin:
            obj["origin"] = imported["origin"]
        if record.status != imported.get("imported_status", "active"):
            obj[LOCAL_STATE_KEY] = _local_state(record, identities)
        if links:
            obj["links"] = [*(obj.get("links") or []), *({**link, "origin": origin} for link in links)]
        return obj

    provenance = record.metadata.get(PROVENANCE_META_KEY) or {}
    fields = record.metadata.get(FIELDS_META_KEY) or {}
    obj: dict[str, Any] = {
        "identifier": identities[record.id][1],
        "rev": identities[record.id][2],
        "protocol_version": PROTOCOL_VERSION,
        "media_type": "text/plain",
        "created_at": provenance.get("at") or exported_at,
        **fields,
        "body": record.content,
    }
    if identities[record.id][0] != origin:
        obj["origin"] = identities[record.id][0]
    if record.status == "deleted":
        obj["valid_until"] = _iso_from_timestamp(record.deleted_at)
    revision = record.metadata.get(REVISION_META_KEY)
    if revision is not None:
        links = [{"target": revision["identifier"], "rel": "supersedes", "rev": parent} for parent in revision["parents"]] + links
    links = [*(fields.get("links") or []), *links]
    if links:
        obj["links"] = links
    obj.update(_forgotten(record))
    obj["skink.provenance"] = provenance or None
    obj[ENGINE_KEY] = {
        "canonical": record.model_dump(mode="json", exclude={"content"}),
        "raw": raw.model_dump(mode="json") if raw is not None else None,
    }
    return obj


def _forgotten(record: CanonicalMemoryRecord) -> dict[str, Any]:
    return {FORGOTTEN_KEY: record.metadata[FORGOTTEN_META_KEY]} if is_marked(record) else {}


def _exported_match(obj: dict[str, Any]) -> bool:
    value: Any = obj
    for key in (ENGINE_KEY, "canonical", "metadata", MATCHED_FORGET):
        if not isinstance(value, dict):
            return False
        value = value.get(key)
    return value is True


def _local_state(record: CanonicalMemoryRecord, identities: dict[str, tuple[str, str, str]]) -> dict[str, Any]:
    """What happened here to an imported memory, so a later import of this
    export retires it again. It can only ever retire the memory it's on."""
    state: dict[str, Any] = {"status": record.status}
    if record.deleted_at is not None:
        state["deleted_at"] = _iso_from_timestamp(record.deleted_at)
    successor = identities.get(record.superseded_by or "")
    if successor is not None:
        state["superseded_by"] = {"origin": successor[0], "identifier": successor[1]}
    return state


# The bundle form (SPEC 4.1)


def write_bundle_dir(export: dict[str, Any], directory: Path) -> None:
    """Writes an inline export as a bundle directory: `manifest.json` plus
    one JSON Lines file each for tombstones and memories."""
    manifest = {k: v for k, v in export.items() if k not in ("tombstones", "memories")}
    files = []
    for kind in ("tombstones", "memories"):
        data = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in export.get(kind, [])).encode()
        write_private(directory / f"{kind}.jsonl", data)
        files.append({"path": f"{kind}.jsonl", "kind": kind, "count": len(export.get(kind, [])), "checksum": _sha256(data)})
    manifest["files"] = files
    write_private(directory / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def read_bundle(path: Path) -> dict[str, Any]:
    """Reads an export in any form SPEC 4.1 allows (an inline JSON file, a
    bundle directory, or a `.tar` or `.zip` of one) as one inline export.
    Raises BundleError if it can't."""
    if path.is_dir():
        return _read_files(lambda name: _read_dir_file(path, name))
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            members = {m.name: m for m in archive.getmembers() if m.isfile()}
            return _read_files(_archive_reader(members, lambda m: archive.extractfile(m).read()))
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            members = {name: name for name in archive.namelist() if not name.endswith("/")}
            return _read_files(_archive_reader(members, archive.read))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise BundleError(f"not JSON: {error}") from None


def _safe_name(name: str) -> str:
    parts = PurePosixPath(name).parts
    if not parts or name.startswith("/") or ".." in parts:
        raise BundleError(f"the file path {name!r} leaves the bundle")
    return "/".join(parts)


def _read_dir_file(directory: Path, name: str) -> bytes:
    target = (directory / _safe_name(name)).resolve()
    if directory.resolve() not in target.parents:
        raise BundleError(f"the file path {name!r} leaves the bundle")
    if not target.is_file():
        raise BundleError(f"the bundle has no file {name!r}")
    return target.read_bytes()


def _archive_reader(members: dict[str, Any], read):
    manifests = sorted((name for name in members if PurePosixPath(name).name == "manifest.json"), key=len)
    if not manifests:
        raise BundleError("the archive has no manifest.json")
    base = PurePosixPath(manifests[0]).parent

    def reader(name: str) -> bytes:
        relative = name if name == "manifest.json" else _safe_name(name)
        full = str(base / relative) if str(base) != "." else relative
        if full not in members:
            raise BundleError(f"the bundle has no file {name!r}")
        return read(members[full])

    return reader


def _read_files(read) -> dict[str, Any]:
    try:
        manifest = json.loads(read("manifest.json"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise BundleError(f"manifest.json isn't JSON: {error}") from None
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list):
        raise BundleError("a bundle's manifest lists its record files in `files`")
    export = {k: v for k, v in manifest.items() if k != "files"}
    export["tombstones"], export["memories"] = [], []
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise BundleError("every entry in `files` needs a string `path`")
        if entry.get("kind") == "references":
            continue
        if entry.get("kind") not in ("tombstones", "memories"):
            raise BundleError(f"unknown file kind {entry.get('kind')!r}")
        data = read(entry["path"])
        checksum = entry.get("checksum")
        if isinstance(checksum, str) and checksum.startswith("sha256:") and checksum != _sha256(data):
            raise BundleError(f"{entry['path']} fails its checksum")
        records = []
        for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    raise BundleError(f"{entry['path']} line {number} isn't JSON") from None
        if isinstance(entry.get("count"), int) and entry["count"] != len(records):
            raise BundleError(f"{entry['path']} has {len(records)} records, not the {entry['count']} its manifest says")
        export[entry["kind"]].extend(records)
    return export


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


# Import


def _parse_export(bundle: Any) -> tuple[dict[str, Any], list[Any], list[Any]]:
    """The manifest, tombstones and memories of an inline export, or of
    Skink's earlier `{manifest, memories}` shape."""
    if not isinstance(bundle, dict):
        raise BundleError("an export is a JSON object")
    if "manifest" in bundle:
        manifest = bundle["manifest"]
        if not isinstance(manifest, dict):
            raise BundleError("`manifest` must be an object")
    else:
        manifest = {k: v for k, v in bundle.items() if k not in ("tombstones", "memories")}
        if not isinstance(manifest.get("origin"), str):
            raise BundleError("an export's manifest needs a string `origin`")
    if "memories" not in bundle:
        raise BundleError("an export needs `memories`")
    memories, tombstones = bundle["memories"], bundle.get("tombstones", [])
    if not isinstance(memories, list):
        raise BundleError("`memories` must be a list")
    if not isinstance(tombstones, list):
        raise BundleError("`tombstones` must be a list")
    if manifest.get("origin") is not None and not isinstance(manifest.get("origin"), str):
        raise BundleError("the manifest's `origin` must be a string")
    if not isinstance(manifest.get("skink.raw_log", []), list):
        raise BundleError("`skink.raw_log` must be a list")
    return manifest, tombstones, memories


def check_bundle(bundle: Any) -> None:
    """Raises BundleError if import_bundle would, and changes nothing."""
    _parse_export(bundle)


def import_bundle(
    bundle: Any,
    storage_dir: Path,
    *,
    embedding: str = DEFAULT_EMBEDDING,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Imports an OMP export into a MilaMem store and returns a receipt: one
    entry per tombstone, then one per memory, with `outcome` accepted,
    unchanged, conflict, rejected, omitted (forgotten at its origin) or
    forgotten. Raises BundleError, changing nothing, if the export as a
    whole is malformed."""
    manifest, tombstones, memories = _parse_export(bundle)
    bundle_origin = manifest.get("origin")

    now = now or datetime.now(timezone.utc)
    local_origin = store_origin(storage_dir)
    raw_store, canonical_store = _load(storage_dir)
    history_in(storage_dir).opened(raw_store, canonical_store)
    map_store = AgentMapStore(storage_dir)
    tool_store = SiteToolStore(storage_dir)
    restoring_into_empty_store = (
        not canonical_store.records and not map_store.records() and not tool_store.records()
    )
    importer = _Importer(raw_store, canonical_store, local_origin, now, restoring_into_empty_store)

    tombstone_receipt = [importer.import_tombstone(t, bundle_origin, legacy=False) for t in tombstones]
    receipt: list[dict[str, Any] | None] = [
        None if is_map_object(obj) else importer.import_object(obj, bundle_origin) for obj in memories
    ]
    map_receipt = import_maps(
        [(index, obj) for index, obj in enumerate(memories) if receipt[index] is None],
        bundle_origin,
        map_store,
        tool_store=tool_store,
        local_origin=local_origin,
        restoring_into_empty_store=restoring_into_empty_store,
        now=now,
    )
    receipt = [entry if entry is not None else map_receipt[index] for index, entry in enumerate(receipt)]
    importer.apply_supersession()
    importer.record_imported_status()
    importer.leave_out_sealed_messages()
    importer.queue_for_consolidation()
    importer.import_raw_log(manifest.get("skink.raw_log", []), bundle_origin)

    save_stores(storage_dir, raw_store, canonical_store)
    if any(record.content for record in importer.created):
        _warm_recall(storage_dir, embedding)
    return tombstone_receipt + receipt


class _Importer:
    def __init__(self, raw_store, canonical_store, local_origin: str, now: datetime, restoring_into_empty_store: bool):
        self.raw_store = raw_store
        self.canonical_store = canonical_store
        self.local_origin = local_origin
        self.now = now
        self.provenance = import_provenance()
        self.created: list[CanonicalMemoryRecord] = []
        self.omitted_text: set[tuple[str, str]] = set()
        self.omitted_sources: set[tuple[str, str]] = set()
        self.by_identity: dict[tuple[str, str], list[int]] = {}
        for index, record in enumerate(canonical_store.records):
            origin, identifier, _ = _identity(record, local_origin)
            self.by_identity.setdefault((origin, identifier), []).append(index)
        self.restoring_into_empty_store = restoring_into_empty_store
        self.had_memories = bool(canonical_store.records)
        self.sequence = max(
            [r.sequence for r in raw_store.records] + [r.sequence for r in canonical_store.records], default=0
        )

    def _records(self, key: tuple[str, str]) -> list[tuple[int, CanonicalMemoryRecord]]:
        return [(i, self.canonical_store.records[i]) for i in self.by_identity.get(key, [])]

    def _tombstones(self, key: tuple[str, str]) -> list[dict[str, Any]]:
        return [t for _, record in self._records(key) for t in _tombstones_of(record)]

    def import_tombstone(self, tombstone: Any, bundle_origin: str | None, *, legacy: bool) -> dict[str, Any]:
        if not isinstance(tombstone, dict) or not isinstance(tombstone.get("identifier"), str):
            return {"outcome": "rejected", "reason": "not a tombstone with a string identifier"}
        origin = tombstone.get("origin", bundle_origin)
        entry = {"identifier": tombstone["identifier"], "origin": origin}
        if not isinstance(origin, str):
            return {**entry, "outcome": "rejected", "reason": "no origin in the manifest or the tombstone"}
        if origin == self.local_origin and not self.restoring_into_empty_store:
            return {**entry, "outcome": "rejected", "reason": "a tombstone can't forget a memory this store made"}
        if "rev" in tombstone and not (isinstance(tombstone["rev"], str) and tombstone["rev"]):
            return {**entry, "outcome": "rejected", "reason": "`rev` must be a non-empty string"}
        if "forgotten_at" in tombstone and _parse_timestamp(tombstone["forgotten_at"]) is None:
            return {**entry, "outcome": "rejected", "reason": "`forgotten_at` isn't an ISO 8601 time"}
        record = _legacy_tombstone(tombstone, origin) if legacy else {k: tombstone[k] for k in TOMBSTONE_FIELDS if k in tombstone}
        record["origin"] = origin
        if record.get("reason") not in (None, *TOMBSTONE_REASONS):
            record.pop("reason")

        key = (origin, tombstone["identifier"])
        if record in self._tombstones(key):
            return {**entry, "outcome": "unchanged"}
        forgotten_at = _parse_timestamp(record.get("forgotten_at")) or self.now.timestamp()
        sealed = []
        for index, held in self._records(key):
            if not _is_placeholder(held) and _covers([record], _identity(held, self.local_origin)[2]):
                self._seal(index, forgotten_at)
                sealed.append(held.id)

        holders = self._records(key)
        if holders:
            index, holder = holders[0]
            imported = holder.metadata[OMP_META_KEY]
            imported = {**imported, "tombstones": [*(imported.get("tombstones") or []), record]}
            self.canonical_store.records[index] = holder.model_copy(update={"metadata": {**holder.metadata, OMP_META_KEY: imported}})
        else:
            placeholder = {"identifier": tombstone["identifier"]}
            self._create(placeholder, origin, content="", status="deleted", deleted_at=forgotten_at, envelope=placeholder)
            created = self.canonical_store.records[-1]
            imported = {**created.metadata[OMP_META_KEY], "placeholder": True, "tombstones": [record]}
            self.canonical_store.records[-1] = created.model_copy(update={"metadata": {**created.metadata, OMP_META_KEY: imported}})
        if sealed:
            return {**entry, "outcome": "forgotten", "local_ids": sealed}
        return {**entry, "outcome": "accepted"}

    def _seal(self, index: int, forgotten_at: float) -> None:
        """Deleted for recall and left out of every export; the text stays."""
        record = self.canonical_store.records[index]
        self.canonical_store.records[index] = record.model_copy(update={"status": "deleted", "deleted_at": forgotten_at})
        pending = self.canonical_store.pending_consolidation_ids
        if record.id in pending:
            pending.remove(record.id)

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
        if obj.get("tombstone") is True:
            return self.import_tombstone(obj, bundle_origin, legacy=True)

        key = (origin, obj["identifier"])
        rev = obj.get("rev") or mint_rev(obj["identifier"], _parents(obj), obj["body"])
        entry["rev"] = rev
        held = [(i, r) for i, r in self._records(key) if not _is_placeholder(r)]
        held_revs = {_identity(r, self.local_origin)[2]: (i, r) for i, r in held}
        if _covers(self._tombstones(key), rev):
            self.omitted_text |= {(origin, text) for text in (obj["body"], *_messages(obj))}
            if sources := _shared_sources(obj):
                self.omitted_sources.update(sources)
                # A linked sibling can arrive in a later bundle. Keep only
                # the link on the imported tombstone holder, never the body.
                for index, holder in self._records(key):
                    imported = holder.metadata.get(OMP_META_KEY)
                    if imported and _covers(_tombstones_of(holder), rev):
                        refs = {tuple(item) for item in imported.get("omitted_sources", [])}
                        imported = {**imported, "omitted_sources": sorted(refs | sources)}
                        self.canonical_store.records[index] = holder.model_copy(
                            update={"metadata": {**holder.metadata, OMP_META_KEY: imported}}
                        )
                        break
            return {**entry, "outcome": "omitted", "reason": "forgotten at its origin"}
        if rev in held_revs:
            # A corrected copy can withdraw the source without changing the
            # revision. Only the previously imported envelope knows its words.
            index, record = held_revs[rev]
            previous = record.metadata.get(OMP_META_KEY)
            engine = obj.get(ENGINE_KEY)
            if previous and isinstance(engine, dict) and engine.get("source_left_out") == "sealed":
                self.omitted_text |= {(origin, text) for text in _messages(previous["object"])}
            if previous and (sources := _shared_sources(obj)):
                previous = {**previous, "object": _with_shared_sources(previous["object"], sources)}
                self.canonical_store.records[index] = record.model_copy(
                    update={"metadata": {**record.metadata, OMP_META_KEY: previous}}
                )
            return {**entry, "outcome": "unchanged", "local_id": record.id}
        if origin == self.local_origin and not self.restoring_into_empty_store:
            return {**entry, "outcome": "rejected", "reason": "claims to come from this store, which never made it"}
        reason = _unsupported(obj)
        if reason is not None:
            return {**entry, "outcome": "rejected", "reason": reason}

        status, deleted_at = self._own_status(obj)
        record = self._create(obj, origin, content=obj["body"], status=status, deleted_at=deleted_at, rev=rev)
        result = {**entry, "outcome": "accepted", "local_id": record.id}
        if held and not self._ordered(obj, rev, [r for _, r in held]):
            result.update(outcome="conflict", reason="a concurrent revision of a memory held here; both are kept")
        return result

    def _ordered(self, obj: dict[str, Any], rev: str, held: list[CanonicalMemoryRecord]) -> bool:
        """Whether the new revision and every held one are ordered by
        `supersedes` links or `ancestors` (SPEC 3.3.1)."""
        older = _older_revs(obj)
        for record in held:
            held_obj = (record.metadata.get(OMP_META_KEY) or {}).get("object") or {}
            held_rev = _identity(record, self.local_origin)[2]
            if held_rev not in older and rev not in _older_revs(held_obj):
                return False
        return True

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

    def _create(
        self,
        obj: dict[str, Any],
        origin: str,
        *,
        content: str,
        status: str,
        deleted_at: float | None,
        envelope: dict[str, Any] | None = None,
        rev: str | None = None,
    ) -> CanonicalMemoryRecord:
        envelope = envelope or import_envelope(obj, self.local_origin, self.now)
        if rev is not None:
            envelope = {**envelope, "rev": rev}
        metadata = {
            PROVENANCE_META_KEY: self.provenance,
            OMP_META_KEY: {"origin": origin, "object": envelope},
        }
        if FORGOTTEN_KEY in obj:
            metadata[FORGOTTEN_META_KEY] = obj[FORGOTTEN_KEY]
        taken = {record.id for record in self.canonical_store.records}
        record_id = obj["identifier"] if obj["identifier"] not in taken else f"canonical:{uuid.uuid4().hex}"
        record = append_record(
            self.raw_store, self.canonical_store, record_id, content, metadata, self._next_sequence(), status=status, deleted_at=deleted_at
        )
        # A merge can leave a copy of the fact here unmarked, so keep the
        # request eligible for recall. A restore can withhold the request
        # itself without copying its links or reasons into local metadata.
        if not self.had_memories and _exported_match(obj) and is_request(record):
            record.metadata[MATCHED_FORGET] = True
        self.by_identity.setdefault((origin, obj["identifier"]), []).append(len(self.canonical_store.records) - 1)
        if content:
            self.created.append(record)
        return record

    def apply_supersession(self) -> None:
        """Links among memories this import created, and the order among
        revisions of one memory. A `supersedes` link to another memory
        retires its target only when both come from the same origin and this
        import created both, so an export can't retire memories already here
        or another origin's."""
        created_ids = {record.id for record in self.created}
        created_indices = {
            index for index, record in enumerate(self.canonical_store.records) if record.id in created_ids
        }
        for index in sorted(created_indices):
            record = self.canonical_store.records[index]
            imported = record.metadata[OMP_META_KEY]
            origin, obj = imported["origin"], imported["object"]
            for link in obj.get("links") or []:
                if link.get("rel") == "supersedes" and link.get("target") != obj["identifier"] and link.get("origin", origin) == origin:
                    for target in self.by_identity.get((origin, link.get("target")), []):
                        self._retire(created_indices, target, record.id)
            local = obj.get(LOCAL_STATE_KEY)
            successor = local.get("superseded_by") if isinstance(local, dict) else None
            if isinstance(successor, dict):
                successor_indices = self.by_identity.get((successor.get("origin"), successor.get("identifier")), [])
                if successor_indices and record.status == "superseded":
                    self.canonical_store.records[index] = record.model_copy(
                        update={"superseded_by": self.canonical_store.records[successor_indices[0]].id}
                    )
        self._order_revisions(created_ids)

    def _order_revisions(self, created_ids: set[str]) -> None:
        """Within one memory, a revision another names in `supersedes` or
        `ancestors` is superseded by it."""
        for key, indices in self.by_identity.items():
            group = [i for i in indices if not _is_placeholder(self.canonical_store.records[i])]
            if len(group) < 2 or not any(self.canonical_store.records[i].id in created_ids for i in group):
                continue
            for i in group:
                older = self.canonical_store.records[i]
                older_rev = _identity(older, self.local_origin)[2]
                for j in group:
                    newer = self.canonical_store.records[j]
                    newer_obj = (newer.metadata.get(OMP_META_KEY) or {}).get("object") or {}
                    if i != j and older.status == "active" and older_rev in _older_revs(newer_obj):
                        self.canonical_store.records[i] = older.model_copy(update={"status": "superseded", "superseded_by": newer.id})
                        break

    def _retire(self, created_indices: set[int], index: int, successor_id: str) -> None:
        if index not in created_indices:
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

    def leave_out_sealed_messages(self) -> None:
        """An older copy can still hold the message of a memory it's too late
        to import. It doesn't come in with the others from that message."""
        if not self.omitted_text:
            return
        self.omitted_text |= _shared_messages(self.canonical_store.records, self.omitted_sources)
        # A matching delete request may also have arrived earlier. Leave it
        # on disk, but don't forward it again, even on a later export.
        for index, raw in enumerate(self.raw_store.records):
            source = raw.metadata.get(RAW_LOG_ORIGIN_META_KEY)
            if RAW_LOG_META_KEY in raw.metadata and (source, raw.content) in self.omitted_text:
                self.raw_store.records[index] = raw.model_copy(
                    update={"metadata": {**raw.metadata, RAW_LOG_SEALED_META_KEY: True}}
                )
        # An unchanged sibling may have arrived before the tombstone.
        for index, record in enumerate(self.canonical_store.records):
            imported = record.metadata.get(OMP_META_KEY)
            if imported is None:
                continue
            obj = without_message(imported["object"], imported["origin"], self.omitted_text)
            if obj is not imported["object"]:
                imported = {**imported, "object": obj}
                self.canonical_store.records[index] = record.model_copy(
                    update={"metadata": {**record.metadata, OMP_META_KEY: imported}}
                )

    def queue_for_consolidation(self) -> None:
        pending = self.canonical_store.pending_consolidation_ids
        statuses = {record.id: record.status for record in self.canonical_store.records}
        for record in self.created:
            if statuses.get(record.id) == "active" and record.id not in pending:
                pending.append(record.id)

    def import_raw_log(self, raw_log: list[Any], bundle_origin: str | None) -> None:
        """Delete requests from a Skink export's raw log, kept as inert
        records so a later export carries them again."""
        known = {record.id for record in self.raw_store.records}
        for item in raw_log:
            if not isinstance(item, dict) or not isinstance(item.get("metadata"), dict):
                continue
            if item["metadata"].get("record_type") != "delete_request":
                continue
            if not isinstance(item.get("id"), str) or not isinstance(item.get("content"), str) or item["id"] in known:
                continue
            source = item.get("origin")
            if not isinstance(source, str) or not source:
                source = bundle_origin
            if (source, item["content"]) in self.omitted_text:
                continue
            self.raw_store.records.append(
                RawMemoryRecord(
                    id=item["id"],
                    content=item["content"],
                    metadata={"record_type": "delete_request", RAW_LOG_META_KEY: item, RAW_LOG_ORIGIN_META_KEY: source},
                    sequence=self._next_sequence(),
                )
            )
            known.add(item["id"])

    def _next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence


def append_record(
    raw_store,
    canonical_store,
    record_id: str,
    content: str,
    metadata: dict[str, Any],
    sequence: int,
    *,
    status: str = "active",
    deleted_at: float | None = None,
) -> CanonicalMemoryRecord:
    """A raw record and its canonical projection, written as MilaMem's
    retain would, without its duplicate check or consolidation judge."""
    raw_id = uuid.uuid4().hex
    raw_store.records.append(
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
    canonical_store.records.append(record)
    return record


def next_sequence(raw_store, canonical_store) -> int:
    return max([r.sequence for r in raw_store.records] + [r.sequence for r in canonical_store.records], default=0) + 1


def _malformed(obj: dict[str, Any]) -> str | None:
    provenance = obj.get("provenance")
    if provenance is not None and not (isinstance(provenance, list) and all(isinstance(e, dict) for e in provenance)):
        return "`provenance` must be a list of objects"
    links = obj.get("links")
    if links is not None and not (
        isinstance(links, list) and all(isinstance(l, dict) and isinstance(l.get("target"), str) for l in links)
    ):
        return "`links` must be a list of objects with a string `target`"
    if "rev" in obj and not (isinstance(obj["rev"], str) and obj["rev"]):
        return "`rev` must be a non-empty string"
    ancestors = obj.get("ancestors")
    if ancestors is not None and not (isinstance(ancestors, list) and all(isinstance(a, str) for a in ancestors)):
        return "`ancestors` must be a list of strings"
    for field in ("valid_until", "forgotten_at", "created_at"):
        if field in obj and _parse_timestamp(obj[field]) is None:
            return f"`{field}` isn't an ISO 8601 time"
    if FORGOTTEN_KEY in obj:
        mark = obj[FORGOTTEN_KEY]
        if not isinstance(mark, dict) or _parse_timestamp(mark.get("at")) is None:
            return f"`{FORGOTTEN_KEY}` must be an object with an ISO 8601 time, `at`"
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


def _warm_recall(storage_dir: Path, embedding: str) -> None:
    """Embeds the imported memories now, so the first turn's recall doesn't
    pay for them against the 2.5-second deadline."""
    memory = build_memory_system("milamem", storage_dir=storage_dir, llm="none", embedding=embedding)
    memory.recall(query="warm up imported memories", top_k=1)


def load_stores(storage_dir: Path):
    return _load(storage_dir)


def save_stores(storage_dir: Path, raw_store, canonical_store) -> None:
    save_raw_store(str(storage_dir / "raw.json"), raw_store)
    save_canonical_store(str(storage_dir / "canonical.json"), canonical_store)
    history_in(storage_dir).saved(canonical_store)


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
