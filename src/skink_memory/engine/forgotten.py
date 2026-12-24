"""The mark on a memory the user asked Skink to forget (SKK-496, SKK-578).

Nothing else about the memory changes: recall still returns it, and says it's
forgotten, so the assistant knows not to bring it up. The person is never shown
it, nor what they asked to forget.

These work on a store the caller has loaded, and leave saving it to them.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from .keep import ASKED_TO_FORGET, DERIVED_FROM_META_KEY, typed_by_user

if TYPE_CHECKING:
    from .design.storage_type.canonical_projection import CanonicalMemoryRecord
    from .design.storage_type.store_state import CanonicalMemoryStoreState

# {"at": when it was forgotten, ISO 8601}
FORGOTTEN_META_KEY = "skink/forgotten"


def is_marked(record: CanonicalMemoryRecord) -> bool:
    return FORGOTTEN_META_KEY in record.metadata


def mark(store: CanonicalMemoryStoreState, ids: Collection[str]) -> list[str]:
    """Marks the active memories among `ids`. Returns the ones it marked: one
    that was marked already keeps its time."""
    at = datetime.now(timezone.utc).isoformat()
    marked = []
    for position, record in enumerate(store.records):
        if record.id in ids and record.status == "active" and not is_marked(record):
            metadata = {**record.metadata, FORGOTTEN_META_KEY: {"at": at}}
            store.records[position] = record.model_copy(update={"metadata": metadata})
            marked.append(record.id)
    return marked


def clear(store: CanonicalMemoryStoreState, ids: Collection[str]) -> list[str]:
    """Takes the mark off the active memories among `ids`, and returns those.
    Consolidation passed them over, so it looks at them next time."""
    cleared = []
    for position, record in enumerate(store.records):
        if record.id in ids and record.status == "active" and is_marked(record):
            metadata = {k: v for k, v in record.metadata.items() if k != FORGOTTEN_META_KEY}
            store.records[position] = record.model_copy(update={"metadata": metadata})
            cleared.append(record.id)
    pending = store.pending_consolidation_ids
    pending.extend(record_id for record_id in cleared if record_id not in pending)
    return cleared


def is_request(record: CanonicalMemoryRecord) -> bool:
    """Whether it says what the user asked to forget. A page can hold the same
    words, and a memory of a page stays in view. An imported one is a request
    unless it says it came from somewhere else: hiding is the safe mistake."""
    if not record.content.startswith(ASKED_TO_FORGET):
        return False
    provenance = record.metadata.get("skink/provenance")
    if not isinstance(provenance, dict) or provenance.get("source") != "import":
        return typed_by_user(record.metadata)
    arrived = (record.metadata.get("skink/omp") or {}).get("object") or {}
    claimed = arrived.get("skink.provenance")
    return not isinstance(claimed, dict) or claimed.get("source") not in ("observed", "inferred", "conversation")


def forgotten_messages(store: CanonicalMemoryStoreState) -> set[str]:
    """The messages that forgotten memories were written from."""
    sources = [record.metadata.get(DERIVED_FROM_META_KEY) for record in store.records if is_marked(record)]
    return {source["content"] for source in sources if isinstance(source, dict) and isinstance(source.get("content"), str)}
