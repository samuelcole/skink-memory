"""The app's list of memories: see them, reword one, forget one, or take that
back (SKK-496). For the person, never the model: the agent is offered recall
alone (CONTRACT.md).

It names memories by id, so unlike `delete` it never guesses which one is
meant, and it asks no model. Like everything else here it erases no text: a
reworded memory is replaced by a new one, and a forgotten one is marked
deleted. Recall reads neither."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from skink_memory import omp_exchange as exchange
from skink_memory.engine.keep import DERIVED_FROM_META_KEY
from skink_memory.engine.same_thing import NEWS_ABOUT_META_KEY
from skink_memory.engine.temporal import said_at
from skink_memory.omp_runtime import _Store
from skink_memory.provenance import PROVENANCE_META_KEY

LIST_LIMIT_DEFAULT = 50
LIST_LIMIT_MAX = 100
# What an edit keeps of a memory's descriptive fields. The others, a title or a
# tag for example, are free text that can repeat the old words, so they go too.
KEPT_FIELDS = ("media_type", "valid_from", "valid_until")


class MemoryList:
    def __init__(self, storage_dir: Path):
        self.storage_dir = storage_dir

    def list(self, *, query: str = "", after: str | None = None, limit: int = LIST_LIMIT_DEFAULT) -> dict[str, Any]:
        """Newest first. `total` counts every match, not only this page."""
        store = _Store(self.storage_dir)
        # Retired memories keep their place, so a page can start after one that
        # was reworded or forgotten since it was shown.
        ranked = [
            record
            for _, record in sorted(
                enumerate(store.canonical.records),
                key=lambda item: (said_at(item[1].metadata), item[1].sequence, item[0]),
                reverse=True,
            )
        ]
        wanted = query.strip().casefold()
        start = 0
        if after is not None:
            start = next((i + 1 for i, record in enumerate(ranked) if record.id == after), len(ranked))

        def matches(record) -> bool:
            return _current(store, record) and wanted in record.content.casefold()

        rest = [record for record in ranked[start:] if matches(record)]
        return {
            "memories": [_view(record) for record in rest[:limit]],
            "total": sum(map(matches, ranked)),
            "more": len(rest) > limit,
        }

    def edit(self, memory_id: str, content: str, provenance: dict[str, Any]) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        old = _find(store, memory_id)
        if old is None or not _current(store, old):
            return {"memory": None}
        if content == old.content:
            return {"memory": _view(old)}
        origin, identifier, rev = exchange._identity(old, store.origin)
        # Now the person's own words, whoever wrote the memory. It stays news
        # about whatever the old wording was news about.
        kept = {NEWS_ABOUT_META_KEY: old.metadata[NEWS_ABOUT_META_KEY]} if NEWS_ABOUT_META_KEY in old.metadata else {}
        new_id = uuid.uuid4().hex
        store.append(
            new_id,
            content,
            {
                **kept,
                **_kept_fields(old),
                PROVENANCE_META_KEY: provenance,
                exchange.REVISION_META_KEY: {"origin": origin, "identifier": identifier, "parents": [rev]},
            },
            supersedes=[old],
        )
        if old.id in store.canonical.pending_consolidation_ids:
            store.canonical.pending_consolidation_ids.remove(old.id)
        _drop_source(store, old)
        store.save()
        return {"memory": _view(_find(store, new_id))}

    def forget(self, memory_id: str) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        record = _find(store, memory_id)
        if record is None or not _current(store, record):
            return {"forgotten": False}
        _drop_source(store, record)
        store.seal(record, time.time())
        store.save()
        return {"forgotten": True}

    def restore(self, memory_id: str) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        record = _find(store, memory_id)
        if record is None or record.status != "deleted" or store.sealed(record) or exchange._is_placeholder(record):
            return {"memory": None}
        # A newer revision, imported or written through OMP since, has taken
        # its place.
        origin, identifier, rev = exchange._identity(record, store.origin)
        if rev not in store.heads((origin, identifier)):
            return {"memory": None}
        store._replace(record, status="active", deleted_at=None)
        store.canonical.pending_consolidation_ids.append(record.id)
        store.save()
        return {"memory": _view(_find(store, memory_id))}


def _find(store: _Store, memory_id: str):
    return next((record for record in store.canonical.records if record.id == memory_id), None)


def _current(store: _Store, record) -> bool:
    """What recall reads, less what a tombstone covers."""
    return record.status == "active" and not store.sealed(record)


def _kept_fields(record) -> dict[str, Any]:
    # An imported memory holds them in the object it came as.
    if exchange.OMP_META_KEY in record.metadata and exchange.REVISION_META_KEY not in record.metadata:
        fields = record.metadata[exchange.OMP_META_KEY]["object"]
    else:
        fields = record.metadata.get(exchange.FIELDS_META_KEY) or {}
    fields = {k: fields[k] for k in KEPT_FIELDS if k in fields}
    return {exchange.FIELDS_META_KEY: fields} if fields else {}


def _drop_source(store: _Store, record) -> None:
    """Stops recall returning the message `record` was written from.

    One message can hold several memories, and recall can return it whole
    beside any of them, so the old words would come back with the others. The
    message itself stays in the raw store."""
    source = record.metadata.get(DERIVED_FROM_META_KEY)
    if source is None:
        return
    for other in list(store.canonical.records):
        if other.metadata.get(DERIVED_FROM_META_KEY) == source:
            store._replace(other, metadata={k: v for k, v in other.metadata.items() if k != DERIVED_FROM_META_KEY})


def _view(record) -> dict[str, Any]:
    return {"id": record.id, "content": record.content, "provenance": record.metadata.get(PROVENANCE_META_KEY)}
