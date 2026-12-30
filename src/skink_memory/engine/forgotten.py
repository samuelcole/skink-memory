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
from .same_thing import NEWS_ABOUT_META_KEY
from .temporal import parse_temporal_timestamp, said_at

if TYPE_CHECKING:
    from .design.storage_type.canonical_projection import CanonicalMemoryRecord
    from .design.storage_type.store_state import CanonicalMemoryStoreState

# {"at": when it was forgotten, ISO 8601}
FORGOTTEN_META_KEY = "skink/forgotten"
# On the request, not its target. Stays true when the fact is said again.
MATCHED_FORGET = "skink/matched_forget"
LIST_REQUEST = "The user asked to forget a memory in Settings."
# {"at": when the person took that back, ISO 8601}
RESTORED_META_KEY = "skink/restored"


def is_marked(record: CanonicalMemoryRecord) -> bool:
    return FORGOTTEN_META_KEY in record.metadata


def _now(store: CanonicalMemoryStoreState) -> str:
    """Never before anything the person said, though the clock was set back."""
    said = max((said_at(record.metadata) for record in store.records), default=float("-inf"))
    return _iso(max(datetime.now(timezone.utc).timestamp(), said))


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).isoformat()


def mark(
    store: CanonicalMemoryStoreState, ids: Collection[str], *, at: float | None = None
) -> list[str]:
    """Marks the active memories among `ids`, as forgotten when the person
    typed that, `at`, or else now. Returns the ones it marked: one that was
    marked already keeps its time."""
    when = _iso(at) if at is not None and at != float("-inf") else _now(store)
    marked = []
    for position, record in enumerate(store.records):
        if record.id in ids and record.status == "active" and not is_marked(record):
            metadata = {**record.metadata, FORGOTTEN_META_KEY: {"at": when}}
            store.records[position] = record.model_copy(update={"metadata": metadata})
            marked.append(record.id)
    return marked


def clear(store: CanonicalMemoryStoreState, ids: Collection[str]) -> list[str]:
    """Takes the mark off the active memories among `ids`, and returns those.
    One that consolidation hasn't judged yet is still in its queue."""
    cleared = []
    for position, record in enumerate(store.records):
        if record.id in ids and record.status == "active" and is_marked(record):
            metadata = {k: v for k, v in record.metadata.items() if k != FORGOTTEN_META_KEY}
            store.records[position] = record.model_copy(update={"metadata": metadata})
            cleared.append(record.id)
    return cleared


def restore(store: CanonicalMemoryStoreState, memory_id: str) -> bool:
    """Takes the mark off, and notes when: a request to forget that arrives
    late must not put it back. Returns whether there was one."""
    if not clear(store, [memory_id]):
        return False
    at = _now(store)
    for position, record in enumerate(store.records):
        if record.id == memory_id:
            metadata = {**record.metadata, RESTORED_META_KEY: {"at": at}}
            store.records[position] = record.model_copy(update={"metadata": metadata})
    return True


def restored_at(record: CanonicalMemoryRecord) -> float:
    """When the person last took back forgetting it; -inf if they never did."""
    parsed = parse_temporal_timestamp((record.metadata.get(RESTORED_META_KEY) or {}).get("at"))
    return parsed.timestamp() if parsed is not None else float("-inf")


def stands_since(record: CanonicalMemoryRecord) -> float:
    """When the person last said it, or took back forgetting it."""
    return max(said_at(record.metadata), restored_at(record))


def gone_at(record: CanonicalMemoryRecord) -> float:
    """When the person forgot or deleted it; -inf if they didn't."""
    mark = parse_temporal_timestamp((record.metadata.get(FORGOTTEN_META_KEY) or {}).get("at"))
    return max(
        mark.timestamp() if mark is not None else float("-inf"),
        record.deleted_at if record.deleted_at is not None else float("-inf"),
    )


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


def is_list_receipt(record: CanonicalMemoryRecord) -> bool:
    """A Settings receipt names no fact. The target's mark is authoritative."""
    if record.content != LIST_REQUEST:
        return False
    metadata = record.metadata
    original = (metadata.get("skink/omp") or {}).get("object") or {}
    return any(isinstance(source, dict) and source.get("chat_id") == "memory-list"
               for source in (metadata.get("skink/provenance"), original.get("skink.provenance")))


def for_recall(records: list[CanonicalMemoryRecord]) -> list[CanonicalMemoryRecord]:
    """Older requests lack the outcome. Only infer it from a still-marked
    fact they link to, even if that fact isn't eligible for this model."""
    # Settings records the same receipt for every mark. It names nothing
    # to guard, and ten such receipts can fill a whole page before ranking
    # reaches a useful fact. Keep typed requests, even with the same words.
    records = [r for r in records if not is_list_receipt(r)]
    marked = {r.id for r in records if is_marked(r) and not is_request(r)}
    if not marked:
        return records
    result = []
    for record in records:
        meta = record.metadata
        if (MATCHED_FORGET not in meta and is_request(record)
                and not marked.isdisjoint(meta.get(NEWS_ABOUT_META_KEY) or ())):
            record = record.model_copy(update={"metadata": {**meta, MATCHED_FORGET: True}})
        result.append(record)
    return result


def forgotten_messages(store: CanonicalMemoryStoreState) -> set[str]:
    """The messages that forgotten memories were written from. Also once a newer
    memory has replaced one: the message still has the forgotten words."""
    sources = [record.metadata.get(DERIVED_FROM_META_KEY) for record in store.records if is_marked(record)]
    return {source["content"] for source in sources if isinstance(source, dict) and isinstance(source.get("content"), str)}
