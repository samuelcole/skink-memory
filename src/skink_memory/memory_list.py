"""The app's list of memories: see them, reword one, forget one, or take that
back (SKK-496). For the person, never the model: the agent is offered recall
alone (CONTRACT.md).

It names memories by id, so unlike `delete` it never guesses which one is
meant, and it asks no model. Like everything else here it erases no text: a
reworded memory is replaced by a new one, which recall reads instead, and a
forgotten one is marked so (engine/forgotten.py)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skink_memory import omp_exchange as exchange
from skink_memory.engine import forgotten
from skink_memory.engine.keep import CHECKED_META_KEY, CHECKED_ONLY, DERIVED_FROM_META_KEY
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
            return _shown(store, record) and wanted in record.content.casefold()

        rest = [record for record in ranked[start:] if matches(record)]
        return {
            "memories": [_view(record) for record in rest[:limit]],
            "total": sum(map(matches, ranked)),
            "more": len(rest) > limit,
        }

    def edit(
        self,
        memory_id: str,
        content: str,
        provenance: dict[str, Any],
        tells_no_secret: Callable[[str], bool] = lambda content: False,
    ) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        old = _find(store, memory_id)
        if old is None or not _shown(store, old):
            return {"memory": None}
        if content == old.content:
            return {"memory": _view(old)}
        # The new words can repeat the old ones, so an online model isn't asked
        # about them when the old ones were never checked. Saved either way.
        may_ask = CHECKED_META_KEY in old.metadata or not CHECKED_ONLY.get()
        checked = {CHECKED_META_KEY: True} if may_ask and tells_no_secret(content) else {}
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
                **checked,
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

    def forget(
        self, memory_id: str, reason: str = "", tells_no_secret: Callable[[str], bool] = lambda reason: False
    ) -> dict[str, Any]:
        """The memory is forgotten first, and saved so. A model can take long to
        look for passwords in the reason, and it's kept only once one has found
        none. Until then it's nowhere on disk."""
        store = _Store(self.storage_dir)
        record = _find(store, memory_id)
        if record is None or not _shown(store, record):
            return {"forgotten": False}
        forgotten.mark(store.canonical, [memory_id])
        # Forgetting is only the newest thing said about something, so this is
        # kept like a typed "Forget ...". It has the memory's words, so an
        # online model gets it only if it gets the memory.
        said = {"source": "user_turn", "chat_id": "memory-list", "at": datetime.now(timezone.utc).isoformat(), "site": None, "fragment": None}
        checked = {CHECKED_META_KEY: True} if CHECKED_META_KEY in record.metadata else {}
        request_id = uuid.uuid4().hex
        store.append(
            request_id,
            forgotten.request_for(record.content),
            {**checked, PROVENANCE_META_KEY: said, NEWS_ABOUT_META_KEY: [memory_id]},
        )
        store.save()
        reason = " ".join(reason.split())
        if not reason:
            return {"forgotten": True}
        # It can repeat the memory's words, so the same goes for it as for an edit.
        may_ask = CHECKED_META_KEY in record.metadata or not CHECKED_ONLY.get()
        return {"forgotten": True, "reason_kept": may_ask and self._keep_reason(request_id, reason, tells_no_secret)}

    def _keep_reason(self, request_id: str, reason: str, tells_no_secret: Callable[[str], bool]) -> bool:
        try:
            if not tells_no_secret(reason):
                return False
            # Read again: it may have been taken back meanwhile.
            store = _Store(self.storage_dir)
            request = _find(store, request_id)
            if request is None or request.status != "active" or store.sealed(request):
                return False
            # Not in the raw store: nothing there could take it away again.
            store._replace(request, metadata={**request.metadata, forgotten.REASON_META_KEY: reason})
            store.save()
            return True
        except Exception:  # it's forgotten all the same
            return False

    def restore(self, memory_id: str) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        record = _find(store, memory_id)
        if record is None or store.sealed(record):
            return {"memory": None}
        # What `forget` said goes too, also once typing the memory again has
        # taken the mark off. What the person typed themselves stays.
        requests = [
            request
            for request in store.canonical.records
            if request.status == "active"
            and (request.metadata.get(PROVENANCE_META_KEY) or {}).get("chat_id") == "memory-list"
            and request.metadata.get(NEWS_ABOUT_META_KEY) == [memory_id]
        ]
        if not forgotten.restore(store.canonical, memory_id) and not (requests and record.status == "active"):
            return {"memory": None}
        for request in requests:
            store.seal(request, datetime.now(timezone.utc).timestamp())
        store.save()
        return {"memory": _view(_find(store, memory_id))}


def _find(store: _Store, memory_id: str):
    return next((record for record in store.canonical.records if record.id == memory_id), None)


def _shown(store: _Store, record) -> bool:
    """What recall reads, less what a tombstone covers, and less what the user
    asked to forget and the asking: a list of those could give a secret away."""
    if record.status != "active" or store.sealed(record):
        return False
    return not forgotten.is_marked(record) and not forgotten.is_request(record)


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
    view = {"id": record.id, "content": record.content, "provenance": record.metadata.get(PROVENANCE_META_KEY)}
    return {**view, "checked": True} if CHECKED_META_KEY in record.metadata else view
