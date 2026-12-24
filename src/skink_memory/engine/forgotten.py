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

from .keep import ASKED_TO_FORGET, typed_by_user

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
    words, and a memory of a page stays in view. After an import, it can't be
    told any more who typed it."""
    provenance = record.metadata.get("skink/provenance")
    imported = isinstance(provenance, dict) and provenance.get("source") == "import"
    return record.content.startswith(ASKED_TO_FORGET) and (imported or typed_by_user(record.metadata))
