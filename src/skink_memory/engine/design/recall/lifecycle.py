"""Canonical selection for the recall lifecycle."""

from dataclasses import dataclass
from typing import Any, Protocol

from skink_memory.engine.heams_api.api import MemoryEntry

from ..canonical_helpers import _active_canonical_records
from ...keep import typed_by_user
from ...recall_strategies import BaseRecallStrategy, RecallStrategyKind
from ...same_thing import NEWS_ABOUT_META_KEY
from ...temporal import said_at
from ..storage_type import CanonicalMemoryRecord

_RECORD_ID_KEY = "_canonical_record_id"


def _redirect_superseded(
    selected: list[MemoryEntry], records: list[CanonicalMemoryRecord]
) -> list[MemoryEntry]:
    """Swaps each superseded hit for its active successor, keeping rank
    order and dropping repeats."""
    by_id = {record.id: record for record in records}
    redirected: list[MemoryEntry] = []
    seen: set[str] = set()
    for entry in selected:
        record = by_id[entry.metadata[_RECORD_ID_KEY]]
        for _ in range(len(by_id)):
            if record.status != "superseded" or record.superseded_by not in by_id:
                break
            record = by_id[record.superseded_by]
        if record.status != "active" or record.id in seen:
            continue
        seen.add(record.id)
        redirected.append(
            MemoryEntry(
                content=record.content,
                metadata=dict(record.metadata),
                score=entry.score,
            )
        )
    return redirected


def _same_thing_links(records: list[CanonicalMemoryRecord]) -> dict[str, set[str]]:
    """Active memories about the same thing, by id, both ways. A memory that
    was replaced passes its links on to the one that replaced it."""
    by_id = {record.id: record for record in records}

    def active(record_id: str | None) -> str | None:
        for _ in range(len(by_id)):
            record = by_id.get(record_id) if record_id is not None else None
            if record is None or record.status == "active":
                return record.id if record is not None else None
            record_id = record.superseded_by if record.status == "superseded" else None
        return None

    links: dict[str, set[str]] = {}
    for record in records:
        for other in record.metadata.get(NEWS_ABOUT_META_KEY) or ():
            a, b = active(record.id), active(other)
            if a is not None and b is not None and a != b:
                links.setdefault(a, set()).add(b)
                links.setdefault(b, set()).add(a)
    return links


def _newest_lead(
    selected: list[MemoryEntry],
    records: list[CanonicalMemoryRecord],
    links: dict[str, set[str]],
) -> list[MemoryEntry]:
    """Puts the newest thing the user typed about each match just ahead of it,
    with the match's score (SKK-455). "Over their cold" barely resembles "How
    am I feeling?", so on its own score the client would drop it and keep
    "feeling sick". The older memory stays, right behind."""
    by_id = {record.id: record for record in records}

    def newest_about(record_id: str) -> str | None:
        # Onward, too: "back together" is news about "forget Julie", which is
        # news about each memory of Julie.
        newest = None
        while True:
            said = said_at(by_id[newest or record_id].metadata)
            newer = [
                other
                for other in links.get(newest or record_id, ())
                if typed_by_user(by_id[other].metadata)
                and said_at(by_id[other].metadata) > said
            ]
            if not newer:
                return newest
            newest = max(newer, key=lambda i: (said_at(by_id[i].metadata), by_id[i].sequence, i))

    scores = {entry.metadata[_RECORD_ID_KEY]: entry.score or 0.0 for entry in selected}
    placed: dict[str, float] = {}
    for match, score in scores.items():
        lead = newest_about(match)
        if lead is not None:
            placed.setdefault(lead, max(scores.get(lead, score), score))
        placed.setdefault(match, score)
    return [
        MemoryEntry(content=by_id[i].content, metadata=by_id[i].metadata, score=score)
        for i, score in placed.items()
    ][: len(selected)]


@dataclass(slots=True)
class RecallOutcome:
    entries: list[MemoryEntry]
    scores: list[float | None]
    effective_top_k: int
    history_size: int


class RecallRuntime(Protocol):
    config: Any
    _recall_strategy: BaseRecallStrategy

    def _save_embedding_cache(self) -> None: ...


class RecallLifecycle:
    def run(
        self,
        runtime: RecallRuntime,
        query: str,
        records: list[CanonicalMemoryRecord],
        *,
        top_k: int,
    ) -> RecallOutcome:
        redirect = runtime.config.recall_redirect_superseded
        links = _same_thing_links(records) if query.strip() and not redirect else {}
        if redirect:
            entries = [
                MemoryEntry(
                    content=record.content,
                    metadata={**record.metadata, _RECORD_ID_KEY: record.id},
                )
                for record in records
                if record.status in ("active", "superseded")
            ]
        else:
            entries = [
                MemoryEntry(
                    content=record.content,
                    metadata={**record.metadata, _RECORD_ID_KEY: record.id}
                    if links
                    else record.metadata,
                )
                for record in _active_canonical_records(records)
            ]
        if not entries:
            return RecallOutcome(
                entries=[],
                scores=[],
                effective_top_k=0,
                history_size=0,
            )

        effective_top_k = top_k if top_k else len(entries)
        if not query.strip():
            selected = entries[-top_k:] if top_k else entries
        else:
            selected = runtime._recall_strategy.rank(entries, query, effective_top_k)
            if runtime.config.recall_strategy.kind != RecallStrategyKind.BM25:
                runtime._save_embedding_cache()
        if redirect:
            selected = _redirect_superseded(selected, records)
        elif links:
            selected = _newest_lead(selected, records, links)

        return RecallOutcome(
            entries=selected,
            scores=[entry.score for entry in selected],
            effective_top_k=effective_top_k,
            history_size=len(_active_canonical_records(records))
            if redirect
            else len(entries),
        )
