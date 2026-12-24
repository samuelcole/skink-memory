import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, NamedTuple, Protocol

from ... import consolidation, forgotten, same_thing
from ...keep import (
    DERIVED_FROM_META_KEY,
    KeepJudgeConfig,
    RulesVerdict,
    judge_keep,
    typed_by_user,
)
from ...temporal import resolve_temporal_metadata, said_at
from ..canonical_helpers import (
    _apply_verdict,
    _untrusted_kind,
    _next_sequence,
    VerdictOutcome,
)
from ..storage_type import (
    BaseCanonicalProjector,
    CanonicalMemoryRecord,
    RawMemoryRecord,
)
from ..storage_type.store_state import CanonicalMemoryStoreState, RawMemoryStoreState


class CandidateResult(NamedTuple):
    """`_candidate_records`'s return value: the windowed+top-k shortlist,
    plus the top-ranked candidate and its similarity score (meaningful only
    for `dedup_strategy.kind == SEMANTIC`; BM25 scores aren't 0-1 scaled)."""

    records: list[CanonicalMemoryRecord]
    top_record: CanonicalMemoryRecord | None = None
    top_score: float | None = None
    # Most similar first, each with its score.
    ranked: tuple[tuple[CanonicalMemoryRecord, float], ...] = ()


@dataclass(slots=True)
class RetainOutcome:
    message: str
    status: Literal["success", "skipped"]
    raw_write_count: int
    canonical_write_count: int
    stored_raw_count: int
    stored_canonical_count: int
    temporal_result: dict[str, Any] = field(default_factory=dict)
    superseded_ids: list[str] = field(default_factory=list)
    consolidation_reason: str | None = None


class RetainRuntime(Protocol):
    config: Any
    _canonical_projector: BaseCanonicalProjector

    def _load_canonical_store(self) -> CanonicalMemoryStoreState: ...

    def _load_raw_store(self) -> RawMemoryStoreState: ...

    def _candidate_records(
        self,
        content: str,
        records: list[CanonicalMemoryRecord],
        *,
        now: datetime,
    ) -> CandidateResult: ...

    def _windowed_active_canonical_records(
        self,
        records: list[CanonicalMemoryRecord],
        *,
        now: datetime,
    ) -> list[CanonicalMemoryRecord]: ...

    def _save_embedding_cache(self) -> None: ...

    def _is_duplicate(
        self,
        content: str,
        active_records: list[CanonicalMemoryRecord],
    ) -> bool: ...

    def _save_raw_store(self, raw_store: RawMemoryStoreState) -> None: ...

    def _save_canonical_store(
        self,
        canonical_store: CanonicalMemoryStoreState,
    ) -> None: ...


def _named_by(
    canonical_store: CanonicalMemoryStoreState, request: CanonicalMemoryRecord
) -> set[str]:
    """Ids of the active memories that name whoever `request` asks to forget,
    leaving out what its own message says."""
    others = [
        record
        for record in canonical_store.records
        if record.status == "active" and record.sequence != request.sequence
    ]
    named = same_thing.names_who_is_forgotten(
        request.content, [record.content for record in others]
    )
    return {others[i].id for i in named}


def _news_metadata(
    canonical_store: CanonicalMemoryStoreState, metadata: dict[str, Any], about: set[str]
) -> dict[str, Any]:
    """`metadata`, news about `about` too, kept in the order of the store."""
    about = about | set(metadata.get(same_thing.NEWS_ABOUT_META_KEY) or ())
    if not about:
        return metadata
    ids = [record.id for record in canonical_store.records if record.id in about]
    return {**metadata, same_thing.NEWS_ABOUT_META_KEY: ids}


def _mark_forgotten(canonical_store: CanonicalMemoryStoreState, request_id: str) -> None:
    """Marks what a request to forget is news about (SKK-578). An earlier
    request isn't something to forget."""
    request = next(record for record in canonical_store.records if record.id == request_id)
    if not forgotten.is_request(request):
        return
    about = set(request.metadata.get(same_thing.NEWS_ABOUT_META_KEY) or ())
    forgotten.mark(
        canonical_store,
        {
            record.id
            for record in canonical_store.records
            if record.id in about and not forgotten.is_request(record)
        },
    )


class RetainLifecycle:
    @staticmethod
    def _link_news(
        runtime: RetainRuntime,
        canonical_store: CanonicalMemoryStoreState,
        new: CanonicalMemoryRecord,
        alike: list[CanonicalMemoryRecord],
        *,
        ask: bool,
    ) -> bool:
        """Skink: keeps, on what the user just said, which earlier memories it
        is news about, so it can lead them at recall: those the model picks
        from the ones `alike`, if it's to be asked, and, for a request to
        forget someone, all that name them. Returns whether the model may be
        asked again: `ask`, unless it just failed."""
        # `new` itself is superseded when it only repeats an earlier memory.
        position = next(
            (
                index
                for index, record in enumerate(canonical_store.records)
                if record.id == new.id and record.status == "active"
            ),
            None,
        )
        if position is None:
            return ask
        about = _named_by(canonical_store, new)
        if ask and alike:
            # In the order they were said: the model follows a story better than
            # a list by similarity. Facts from one message share a sequence
            # number, so this is the order of the store.
            ids = {record.id for record in alike}
            alike = [record for record in canonical_store.records if record.id in ids]
            try:
                picked = same_thing.judge_same_thing(
                    runtime.config.consolidation.llm_model,
                    new.content,
                    [record.content for record in alike],
                )
                about |= {alike[i].id for i in picked}
            except Exception:
                # Fail open, as above: unlinked, it ranks by its own score.
                ask = False
        record = canonical_store.records[position]
        canonical_store.records[position] = record.model_copy(
            update={"metadata": _news_metadata(canonical_store, record.metadata, about)}
        )
        return ask

    def __init__(
        self, *, similarity_floor: float, keep_judge: KeepJudgeConfig | None = None
    ) -> None:
        self.similarity_floor = similarity_floor
        self.keep_judge = keep_judge or KeepJudgeConfig()

    def run(
        self,
        runtime: RetainRuntime,
        content: str,
        metadata: dict[str, Any],
    ) -> RetainOutcome:
        judged = (
            judge_keep(content, self.keep_judge)
            if self.keep_judge.enabled and typed_by_user(metadata)
            else None
        )
        # A kept message becomes the facts the model wrote from it, each a
        # memory of its own pointing back to the message; without facts, the
        # message itself is the memory.
        facts = judged.facts if judged is not None and judged.keep else []
        memories = facts or [content]

        # Candidate lookup runs before either store is touched, so an
        # embedding failure here leaves both stores untouched.
        now = datetime.now(timezone.utc)
        canonical_store = runtime._load_canonical_store()
        dedup_enabled = runtime.config.dedup_strategy.enabled
        dedup_records = (
            runtime._windowed_active_canonical_records(
                canonical_store.records,
                now=now,
            )
            if dedup_enabled
            else []
        )
        candidate_results = [
            runtime._candidate_records(memory, dedup_records, now=now)
            if dedup_enabled
            else CandidateResult(records=[], top_score=None)
            for memory in memories
        ]
        if dedup_enabled:
            runtime._save_embedding_cache()

        # Not persisted yet: projection can raise, so no store write
        # happens until the whole operation is known to succeed.
        raw_store = runtime._load_raw_store()
        temporal_resolution = resolve_temporal_metadata(
            metadata,
            enabled=runtime.config.temporal_metadata.enabled,
            utc_clock=lambda: now,
        )
        raw_record = RawMemoryRecord(
            id=uuid.uuid4().hex,
            content=content,
            metadata=temporal_resolution.metadata,
            sequence=_next_sequence(raw_store.records),
            status="active",
        )
        temporal_result = (
            {
                "temporal_received_at": temporal_resolution.temporal_received_at,
                "temporal_source": temporal_resolution.temporal_source,
            }
            if (
                runtime.config.temporal_metadata.enabled
                and temporal_resolution.temporal_received_at is not None
                and temporal_resolution.temporal_source is not None
            )
            else {}
        )

        def raw_only(message: str) -> RetainOutcome:
            # Raw stays a complete audit trail: nothing is ever erased, but
            # what isn't projected can't be recalled.
            raw_store.records.append(raw_record)
            runtime._save_raw_store(raw_store)
            return RetainOutcome(
                message=message,
                status="skipped",
                raw_write_count=1,
                canonical_write_count=0,
                stored_raw_count=len(raw_store.records),
                stored_canonical_count=len(canonical_store.records),
                temporal_result=temporal_result,
            )

        if judged is not None and not judged.keep:
            return raw_only("Says nothing about the user; kept in the raw store only.")

        # Skink: repeating what a page or a conversation said makes it the user's.
        known = (
            [record for record in dedup_records if _untrusted_kind(record) is None]
            if typed_by_user(raw_record.metadata)
            else dedup_records
        )
        repeated_ids = {
            record.id for record in known if any(runtime._is_duplicate(m, [record]) for m in memories)
        }
        model_answers = not isinstance(judged, RulesVerdict)

        def ask_about(
            candidate_result: CandidateResult, superseded_ids: list[str]
        ) -> list[CanonicalMemoryRecord]:
            return [
                record
                for record, score in candidate_result.ranked
                if score >= same_thing.ASK_FLOOR
                and record.id not in superseded_ids
                and record.id not in repeated_ids
            ][: same_thing.ASK_AT_MOST]

        # Skink: said again, a memory is the newest thing the user said, and no
        # longer forgotten.
        said_again = False
        if typed_by_user(raw_record.metadata):
            for position, record in enumerate(canonical_store.records):
                if record.id in repeated_ids and said_at(raw_record.metadata) > said_at(
                    record.metadata
                ):
                    provenance = raw_record.metadata["skink/provenance"]
                    metadata = {**record.metadata, "skink/provenance": provenance}
                    canonical_store.records[position] = record.model_copy(
                        update={"metadata": metadata}
                    )
                    forgotten.clear(canonical_store, [record.id])
                    said_again = True
                    if forgotten.is_request(record):
                        # Asked again: also about what was said since.
                        alike = next(
                            result
                            for m, result in zip(memories, candidate_results)
                            if runtime._is_duplicate(m, [record])
                        )
                        model_answers = self._link_news(
                            runtime,
                            canonical_store,
                            record,
                            ask_about(alike, []),
                            ask=model_answers,
                        )
                        _mark_forgotten(canonical_store, record.id)
        projected = [
            (index, memory, candidate_result)
            for index, (memory, candidate_result) in enumerate(zip(memories, candidate_results))
            if not (dedup_enabled and runtime._is_duplicate(memory, known))
        ]
        if not projected:
            if said_again:
                runtime._save_canonical_store(canonical_store)
            return raw_only("Memory already exists; skipping duplicate canonical projection.")

        superseded_ids: list[str] = []
        consolidation_reason: str | None = None
        for index, memory, candidate_result in projected:
            canonical_record = runtime._canonical_projector.project(raw_record)
            if facts:
                canonical_record = canonical_record.model_copy(
                    update={
                        "id": f"{canonical_record.id}:{index}" if index else canonical_record.id,
                        "content": memory,
                        "metadata": {
                            **canonical_record.metadata,
                            DERIVED_FROM_META_KEY: {"content": content},
                        },
                    }
                )
            canonical_store.records.append(canonical_record)

            # judge_cluster (same one consolidate() uses) is the sole authority
            # on duplicate/conflict/unrelated once the floor is cleared.
            if (
                dedup_enabled
                # Skink: a request to forget marks what it's about, below, and
                # replaces nothing.
                and not forgotten.is_request(canonical_record)
                and candidate_result.top_record is not None
                and candidate_result.top_score is not None
                and candidate_result.top_score >= self.similarity_floor
                # Skink: this message may already have replaced or repeated it.
                and candidate_result.top_record.id not in superseded_ids
                and candidate_result.top_record.id not in repeated_ids
            ):
                judged_group = [canonical_record, candidate_result.top_record]
                try:
                    verdict = consolidation.judge_cluster(
                        runtime.config.consolidation, judged_group
                    )
                except Exception:
                    # Fail open: an LLM outage shouldn't block retain().
                    verdict = None
                    model_answers = False
                # Skink: a verdict for the older memory would hide what the user
                # just said, so both stay.
                if (
                    verdict is not None
                    and verdict.relationship == "conflict"
                    and verdict.canonical_id != canonical_record.id
                    and typed_by_user(canonical_record.metadata)
                ):
                    verdict = None
                if verdict is not None:
                    record_index_by_id = {
                        record.id: index
                        for index, record in enumerate(canonical_store.records)
                    }
                    verdict_outcome = _apply_verdict(
                        judged_group,
                        verdict,
                        store_records=canonical_store.records,
                        record_index_by_id=record_index_by_id,
                    )
                    superseded_ids.extend(verdict_outcome.superseded_ids)
                    consolidation_reason = verdict_outcome.reason or consolidation_reason
            if typed_by_user(canonical_record.metadata):
                model_answers = self._link_news(
                    runtime,
                    canonical_store,
                    canonical_record,
                    ask_about(candidate_result, superseded_ids),
                    # A model that just failed isn't made to time out again.
                    ask=model_answers,
                )
                _mark_forgotten(canonical_store, canonical_record.id)
            # Marks it as unchecked so consolidate() knows to compare it later.
            canonical_store.pending_consolidation_ids.append(canonical_record.id)

        # Skink: a fact folded into a memory that a later fact of this message
        # then replaced would be lost with it.
        for position, record in enumerate(canonical_store.records):
            if record.id in superseded_ids and record.superseded_by in superseded_ids:
                canonical_store.records[position] = record.model_copy(
                    update={"status": "active", "superseded_by": None, "consolidation_reason": None}
                )
                superseded_ids.remove(record.id)

        raw_store.records.append(raw_record)
        runtime._save_raw_store(raw_store)
        runtime._save_canonical_store(canonical_store)

        return RetainOutcome(
            message="Successfully saved to memory.",
            status="success",
            raw_write_count=1,
            canonical_write_count=len(projected),
            stored_raw_count=len(raw_store.records),
            stored_canonical_count=len(canonical_store.records),
            temporal_result=temporal_result,
            superseded_ids=superseded_ids,
            consolidation_reason=consolidation_reason,
        )
