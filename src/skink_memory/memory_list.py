"""The app's list of memories: see them, reword one, forget one, or take that
back (SKK-496). For the person, never the model: the agent is offered recall
alone (CONTRACT.md).

It names memories by id, so unlike `delete` it never guesses which one is
meant, and it asks no model. Ordinary Forget erases no text: a
reworded memory is replaced by a new one, which recall reads instead, and a
forgotten one is marked so (engine/forgotten.py)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from skink_memory import omp_exchange as exchange
from skink_memory.engine import forgotten
from skink_memory.engine.ai_history import ASKING, history_in
from skink_memory.engine.keep import (
    BROWSING_META_KEY, CHECKED_META_KEY, CHECKED_ONLY, DERIVED_FROM_META_KEY, VISITS_META_KEY,
)
from skink_memory.engine.same_thing import NEWS_ABOUT_META_KEY
from skink_memory.engine.temporal import said_at
from skink_memory.omp_runtime import _Store
from skink_memory.private_files import discard_interrupted_writes
from skink_memory.provenance import PROVENANCE_META_KEY

LIST_LIMIT_DEFAULT = 50
LIST_LIMIT_MAX = 100
LIST_REQUEST = forgotten.LIST_REQUEST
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
        # Whoever had the old words had much the same. Before the question: it
        # shows an AI the new ones.
        new_id = uuid.uuid4().hex
        history = history_in(self.storage_dir)
        history.copy(old.id, new_id)
        asking = ASKING.get()
        if may_ask and asking is not None:
            history.note([new_id], "seen", asking.ai, new=True)
        checked = {CHECKED_META_KEY: True} if may_ask and tells_no_secret(content) else {}
        origin, identifier, rev = exchange._identity(old, store.origin)
        # Now the person's own words, whoever wrote the memory. It stays news
        # about whatever the old wording was news about.
        kept = {NEWS_ABOUT_META_KEY: old.metadata[NEWS_ABOUT_META_KEY]} if NEWS_ABOUT_META_KEY in old.metadata else {}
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

    def clear_browsing(self, host: str | None, under: bool, clear_cache: Callable[[], None]) -> dict[str, int]:
        """Erase history, including marked and superseded visits. Match each
        file independently so a retry finishes an interrupted two-file save."""
        def matches(record) -> bool:
            provenance = record.metadata.get(PROVENANCE_META_KEY)
            if isinstance(provenance, dict) and provenance.get("source") == "import":
                # The original source can identify a visit for removal, never
                # grant it the local app's permission for online recall.
                imported = record.metadata.get(exchange.OMP_META_KEY) or {}
                provenance = (imported.get("object") or {}).get("skink.provenance")
            if not isinstance(provenance, dict) or provenance.get("source") not in ("observed", "inferred"):
                return False
            if host is None:
                return True
            if not isinstance(provenance.get("site"), str):
                return False
            try:
                site = urlsplit(provenance["site"])
            except ValueError:
                return False
            if not under:
                return site.netloc.lower() == host.lower()
            name = (site.hostname or "").rstrip(".")
            domain = host.lower().rstrip(".")
            return name == domain or name.endswith("." + domain)

        raw, canonical = exchange.load_stores(self.storage_dir)
        discard_interrupted_writes(self.storage_dir)
        before = len(raw.records)
        raw.records = [r for r in raw.records if not matches(r)]
        removed = {r.id for r in canonical.records if matches(r)}
        remaining = []
        for record in canonical.records:
            if record.id not in removed:
                remaining.append(record)
            elif tombstones := exchange._tombstones_of(record):
                # As on import, keep only the receipt preventing a sealed
                # revision from coming back, never the visit or its words.
                first = tombstones[0]
                placeholder = {
                    "origin": first["origin"], "object": {"identifier": first["identifier"]},
                    "placeholder": True, "tombstones": tombstones,
                }
                remaining.append(record.model_copy(update={
                    "metadata": {exchange.OMP_META_KEY: placeholder}, "content": "",
                    "status": "deleted", "consolidation_reason": None,
                }))
        canonical.records = remaining
        canonical.pending_consolidation_ids = [i for i in canonical.pending_consolidation_ids if i not in removed]
        if removed or len(raw.records) != before:
            # First, so even a failed write to the cache leaves the records
            # which tell a retry what still needs erasing.
            clear_cache()
            exchange.save_stores(self.storage_dir, raw, canonical)
        return {"removed": len(removed)}

    def forget(
        self, memory_id: str, reason: str = "", tells_no_secret: Callable[[str], bool] = lambda words: False
    ) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        record = _find(store, memory_id)
        if record is None or not _shown(store, record):
            return {"forgotten": False}
        forgotten.mark(store.canonical, [memory_id])
        # A backup can lose the link and the match flag on import. Never
        # repeat the person's words in the request itself.
        said = {
            "source": "user_turn", "chat_id": "memory-list", "at": datetime.now(timezone.utc).isoformat(),
            "site": None, "fragment": None,
        }
        request_id = uuid.uuid4().hex
        store.append(request_id, LIST_REQUEST, {
            PROVENANCE_META_KEY: said, NEWS_ABOUT_META_KEY: [memory_id], forgotten.MATCHED_FORGET: True,
        })
        store.save()
        # A slow or interrupted check must never cost the person the mark.
        reason = " ".join(reason.split())
        if not reason:
            return {"forgotten": True}
        # The reason might repeat the unchecked words.
        may_ask = CHECKED_META_KEY in record.metadata or not CHECKED_ONLY.get()
        return {"forgotten": True, "reason_kept": may_ask and self._keep_reason(request_id, reason, tells_no_secret)}

    def _keep_reason(self, request_id: str, reason: str, tells_no_secret: Callable[[str], bool]) -> bool:
        try:
            if not tells_no_secret(reason):
                return False
            # A restore while the check ran may have retired the request.
            store = _Store(self.storage_dir)
            request = _find(store, request_id)
            if request is None or request.status != "active" or store.sealed(request):
                return False
            # Canonical metadata only, never the request text or its raw source.
            store._replace(request, metadata={**request.metadata, "skink/forget_reason": reason})
            store.save()
            return True
        except Exception:
            return False

    def restore(self, memory_id: str) -> dict[str, Any]:
        store = _Store(self.storage_dir)
        record = _find(store, memory_id)
        if record is None or store.sealed(record) or not forgotten.restore(store.canonical, memory_id):
            return {"memory": None}
        # Keep the existing restore API from leaving an active list request.
        for request in store.canonical.records:
            if (request.status == "active" and request.content == LIST_REQUEST
                    and (request.metadata.get(PROVENANCE_META_KEY) or {}).get("chat_id") == "memory-list"
                    and request.metadata.get(NEWS_ABOUT_META_KEY) == [memory_id]):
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
    if record.metadata.get(BROWSING_META_KEY) and (view["provenance"] or {}).get("source") == "observed":
        view["browsing"] = True
        if VISITS_META_KEY in record.metadata:
            view["visits"] = record.metadata[VISITS_META_KEY]
    return {**view, "checked": True} if CHECKED_META_KEY in record.metadata else view
