import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, NamedTuple, Protocol

from ... import ai_history, consolidation, forgotten, same_thing
from ...keep import (
    ASKED_TO_FORGET,
    BROWSING_META_KEY,
    VISITS_META_KEY,
    CHECKED_META_KEY,
    CHECKED_ONLY,
    LATE,
    SAVING,
    SOURCES_META_KEY,
    CUT,
    DERIVED_FROM_META_KEY,
    KeepJudgeConfig,
    RulesVerdict,
    judge_keep,
    typed_by_user,
    repeats_request,
)
from ...temporal import parse_temporal_timestamp, resolve_temporal_metadata, said_at
from ..canonical_helpers import (
    _apply_verdict,
    _normalized_text,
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


# What a retain answers when the client should ask again later.
NOT_JUDGED = "Not judged yet: no model answered."
# The same, but whoever it names has been forgotten.
NOT_JUDGED_BUT_FORGOT = NOT_JUDGED + " Whoever it names is forgotten."
SAYS_NOTHING = "Says nothing about the user; kept in the raw store only."
TOO_LATE = "Too late: something newer was said or changed."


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

    def _likeness(
        self, texts: list[str], records: list[CanonicalMemoryRecord]
    ) -> list[float]: ...

    def _windowed_active_canonical_records(
        self,
        records: list[CanonicalMemoryRecord],
        *,
        now: datetime,
    ) -> list[CanonicalMemoryRecord]: ...

    def _save_embedding_cache(self) -> None: ...

    def _forget_embeddings(
        self, contents: list[str], kept: list[CanonicalMemoryRecord]
    ) -> None: ...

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
) -> tuple[set[str], list[CanonicalMemoryRecord]]:
    """Ids of the active memories that name whoever `request` asks to forget,
    leaving out what its own message says, and the memories where the name may
    be part of a longer one."""
    others = [
        record
        for record in canonical_store.records
        if record.status == "active"
        and record.id != request.id
        and record.sequence != request.sequence
    ]
    contents = [record.content for record in others]
    named = same_thing.names_who_is_forgotten(request.content, contents)
    perhaps = same_thing.may_name_who_is_forgotten(request.content, contents)
    return {others[i].id for i in named}, [
        others[i] for i in perhaps if not forgotten.is_request(others[i])
    ]


def _news_metadata(
    canonical_store: CanonicalMemoryStoreState, metadata: dict[str, Any], about: set[str]
) -> dict[str, Any]:
    """`metadata`, news about `about` too, kept in the order of the store."""
    about = about | set(metadata.get(same_thing.NEWS_ABOUT_META_KEY) or ())
    if not about:
        return metadata
    ids = [record.id for record in canonical_store.records if record.id in about]
    return {**metadata, same_thing.NEWS_ABOUT_META_KEY: ids}


def _said_in(one: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether two memories' metadata name the same message."""
    said = [metadata.get("skink/provenance") or {} for metadata in (one, other)]
    return bool(said[0].get("chat_id")) and all(
        said[0].get(key) == said[1].get(key) for key in ("source", "chat_id", "at")
    )


def _same_message(one: CanonicalMemoryRecord, other: CanonicalMemoryRecord) -> bool:
    return one.sequence == other.sequence or _said_in(one.metadata, other.metadata)


def _about_to_save(raw_id: str, canonical_last: bool, message: str) -> None:
    if (noted := SAVING.get()) is not None:
        noted(raw_id, canonical_last, message)


def _not_since(
    canonical_store: CanonicalMemoryStoreState, about: set[str], request: CanonicalMemoryRecord
) -> set[str]:
    """`about`, for a late request without what the user said or took back
    since they typed it, or said in that very message: it may have been saved
    already, and what a message states isn't what it asks to forget."""
    # Another chat can deliver a request out of order without knowing it.
    # Without a time, keep the existing behavior for an unflagged request.
    asked = said_at(request.metadata)
    if not LATE.get() and (not forgotten.is_request(request) or asked == float("-inf")):
        return about
    return {
        record.id
        for record in canonical_store.records
        if record.id in about
        and not _same_message(record, request)
        and forgotten.stands_since(record) <= asked
    }


def _said_since_forgotten(
    canonical_store: CanonicalMemoryStoreState, record: CanonicalMemoryRecord, said: float
) -> bool:
    """Whether something typed at `said` is newer than the mark on `record`.
    Another chat can send an older message after the request to forget, without
    knowing it's late. If that can't be told, the memory stays forgotten."""
    for request in canonical_store.records:
        if not forgotten.is_request(request) or forgotten.is_list_receipt(request):
            continue
        at = said_at(request.metadata)
        if (request.metadata.get("skink/provenance") or {}).get("source") == "import":
            # That's when it was imported. It brings along when it was typed.
            arrived = (request.metadata.get("skink/omp") or {}).get("object") or {}
            typed = parse_temporal_timestamp(arrived.get("created_at"))
            at = typed.timestamp() if typed is not None else at
        # A request in other words cannot be compared with already hidden
        # facts. Require a newer statement even if the request was unrelated.
        if at >= said:
            return False
        if at == float("-inf") and record.id in (
            request.metadata.get(same_thing.NEWS_ABOUT_META_KEY) or ()
        ):
            return False
    # The mark can be newer than those: made in the list, or in an import.
    mark = record.metadata[forgotten.FORGOTTEN_META_KEY]
    when = parse_temporal_timestamp(mark.get("at") if isinstance(mark, dict) else None)
    if when is None:
        return False
    return said > when.timestamp()


def _repeats_forgotten(
    runtime: RetainRuntime,
    canonical_store: CanonicalMemoryStoreState,
    content: str,
    memories: list[str],
) -> list[CanonicalMemoryRecord]:
    """The forgotten memories that a message says again, or was the source of."""
    return [
        record
        for record in canonical_store.records
        if record.status == "active"
        and forgotten.is_marked(record)
        and (
            any(runtime._is_duplicate(words, [record]) for words in (content, *memories))
            or (record.metadata.get(DERIVED_FROM_META_KEY) or {}).get("content") == content
        )
    ]


def _gone_since(
    canonical_store: CanonicalMemoryStoreState, record: CanonicalMemoryRecord, typed: float
) -> bool:
    """Whether the user forgot or deleted `record` after they typed a late
    message, or in the same second."""
    marked = forgotten.is_marked(record) and not _said_since_forgotten(
        canonical_store, record, typed
    )
    return marked or (record.deleted_at is not None and record.deleted_at >= typed)


def _newer(
    canonical_store: CanonicalMemoryStoreState, metadata: dict[str, Any]
) -> list[CanonicalMemoryRecord]:
    """What the user has said or taken back since they typed a late message,
    or in the same second."""
    typed = said_at(metadata)
    return [
        record
        for record in canonical_store.records
        if record.status == "active"
        and _untrusted_kind(record) is None
        and not forgotten.is_marked(record)
        and not _said_in(record.metadata, metadata)
        and forgotten.stands_since(record) >= typed
    ]


def _already_there(
    canonical_store: CanonicalMemoryStoreState, facts: list[str], metadata: dict[str, Any]
) -> set[str]:
    """The facts of a late message that the store has, though something since
    replaced them or marked them forgotten: all of them, if the message itself
    was saved before the client could know (SKK-569)."""
    typed = said_at(metadata)
    records = {record.id: record for record in canonical_store.records}
    there: set[str] = set()
    for record in canonical_store.records:
        # A request can have been kept by itself, before a model judged the rest.
        if _said_in(record.metadata, metadata) and not forgotten.is_request(record):
            return set(facts)
        since = _gone_since(canonical_store, record, typed)
        seen: set[str] = set()
        newer = record
        while not since and newer.superseded_by in records and newer.id not in seen:
            seen.add(newer.id)
            newer = records[newer.superseded_by]
            since = forgotten.stands_since(newer) >= typed
        if since:
            there.add(_normalized_text(record.content))
    return {fact for fact in facts if _normalized_text(fact) in there}


_RETRY_COMPARISON = (
    "These two records are extractions from the same message. The first is new; "
    "the second was already saved. If the saved record says everything the new "
    "one says, even in different words, return duplicate with the saved id as "
    "canonical_id. If the new one says everything the saved one says and adds "
    "detail, return duplicate with the new id. If they contradict each other, "
    "return conflict with the new id. Otherwise return related: don't remove "
    "a fact with a distinct detail, qualifier, or time."
)


class _NobodyCanTell(Exception):
    """No model answered whether the user asked to forget a late fact."""


def _meet_what_came_since(
    runtime: RetainRuntime,
    canonical_store: CanonicalMemoryStoreState,
    late: CanonicalMemoryRecord,
    newer: list[CanonicalMemoryRecord],
    typed_words: str,
    similarity_floor: float,
    must_keep: bool,
    brought_back: bool = False,
) -> None:
    """What the user said or did since they typed `late`, applied to it now, as
    it was to what had already arrived (SKK-569): it's marked forgotten, linked
    to newer news about it, or replaced. The newer one always wins. When nothing
    can tell whether they asked to forget it, this raises _NobodyCanTell, or, if
    the message must be kept, it's marked: it stays, and isn't brought up.
    One that `late` just brought back has a forgotten time of its own, already
    compared, so what resembles it doesn't count."""
    typed = said_at(late.metadata)
    fact = [late.content]
    model = runtime.config.consolidation.llm_model

    def put(record_id: str, **changes: Any) -> None:
        for position, record in enumerate(canonical_store.records):
            if record.id == record_id:
                canonical_store.records[position] = record.model_copy(update=changes)

    def link(news: CanonicalMemoryRecord) -> None:
        metadata = _news_metadata(canonical_store, news.metadata, {late.id})
        # A request can arrive before the fact it marks.
        if forgotten.is_request(news):
            metadata[forgotten.MATCHED_FORGET] = True
        put(news.id, metadata=metadata)

    def hidden(record: CanonicalMemoryRecord) -> bool:
        return CHECKED_ONLY.get() and CHECKED_META_KEY not in record.metadata

    def same(record: CanonicalMemoryRecord) -> bool:
        # Said again since, what was saved together is from two messages now.
        if brought_back and said_at(record.metadata) != typed:
            return False
        return _same_message(record, late)

    forgot: list[float] = []
    unanswered = False
    # Also a request that has itself been deleted: that took nothing back. But
    # no model is shown it, so it only counts by name.
    requests = [
        record
        for record in canonical_store.records
        if forgotten.is_request(record)
        and not forgotten.is_list_receipt(record)
        and said_at(record.metadata) >= typed
        and not same(record)
    ]
    for request in requests:
        about = bool(same_thing.names_who_is_forgotten(request.content, fact))
        # The name may be part of a longer one, which only a model can tell.
        perhaps = bool(same_thing.may_name_who_is_forgotten(request.content, fact))
        if not about and request.status != "active":
            about = perhaps
        elif not about:
            try:
                with ai_history.showing((request.id, late.id)):
                    about = hidden(request) or hidden(late) or bool(
                        same_thing.judge_same_thing(model, request.content, fact)
                        or (perhaps and same_thing.judge_same_name(model, request.content, fact))
                    )
            except Exception:
                about = must_keep
                unanswered = True
        if about:
            link(request)
            forgot.append(said_at(request.metadata))
    # A Settings receipt names nothing, so it cannot answer for a late fact.
    # What was forgotten from the list, or deleted, has no words to go by, and
    # no model is shown it, so its likeness has to do. For the rest the request
    # was just asked about: likeness would hide "Karla" for "Karl". Unless it
    # was forgotten from the list, or deleted, after that request.
    # What this message itself asked to forget isn't forgotten since, either.
    answered: dict[str, float] = {}
    for request in canonical_store.records:
        if (
            request.status == "active"
            and forgotten.is_request(request)
            and not forgotten.is_list_receipt(request)
            and said_at(request.metadata) >= typed
        ):
            for record_id in request.metadata.get(same_thing.NEWS_ABOUT_META_KEY) or ():
                asked = said_at(request.metadata)
                answered[record_id] = max(asked, answered.get(record_id, asked))
    gone = [
        record
        for record in canonical_store.records
        if not brought_back
        and not forgotten.is_list_receipt(record)
        and forgotten.gone_at(record) > answered.get(record.id, float("-inf"))
        and _gone_since(canonical_store, record, typed)
        and not _same_message(record, late)
    ]
    if gone:
        likeness = runtime._likeness(fact, gone)
        forgot += [
            max(forgotten.gone_at(record), typed)
            for record, alike in zip(gone, likeness)
            if alike >= same_thing.NAMED_FLOOR
        ]
    if forgot:
        forgotten.mark(canonical_store, [late.id], at=max(forgot))
        return
    if unanswered:
        raise _NobodyCanTell

    news = [record for record in newer if not forgotten.is_request(record) and not hidden(record)]
    if not news or hidden(late):
        return
    like_fact = runtime._likeness(fact, news)
    like_typed = runtime._likeness(same_thing.sentences(typed_words), news)
    alike = sorted(
        (
            (score, record)
            for score, typed_score, record in zip(like_fact, like_typed, news)
            if score >= same_thing.ASK_FLOOR
            and (typed_score >= same_thing.TYPED_FLOOR or score >= same_thing.FACT_FLOOR)
        ),
        key=lambda pair: pair[0],
        reverse=True,
    )
    for position, (score, record) in enumerate(alike):
        try:
            if position == 0 and score >= similarity_floor:
                verdict = consolidation.judge_cluster(runtime.config.consolidation, [record, late])
                if verdict.relationship == "duplicate" or (
                    # As above: a verdict for the older one replaces neither.
                    verdict.relationship == "conflict" and verdict.canonical_id == record.id
                ):
                    reason = "deduplicated" if verdict.relationship == "duplicate" else "conflict_resolved"
                    put(late.id, status="superseded", superseded_by=record.id, consolidation_reason=reason)
                    return
            # What was only restored since was said before: linked, `late` would lead it.
            with ai_history.showing((record.id, late.id)):
                if said_at(record.metadata) >= typed and same_thing.judge_same_thing(
                    model, record.content, fact
                ):
                    link(record)
        except Exception:
            # Fail open, as for any other memory: unlinked, both stay.
            return


def _mark_forgotten(
    canonical_store: CanonicalMemoryStoreState, request_id: str, sequence: int, *, repeated: bool = False
) -> None:
    """Marks what a request to forget is news about (SKK-578). An earlier
    request isn't something to forget."""
    request = next(record for record in canonical_store.records if record.id == request_id)
    if not forgotten.is_request(request):
        return
    about = set(request.metadata.get(same_thing.NEWS_ABOUT_META_KEY) or ())
    about = _not_since(canonical_store, about, request.model_copy(update={"sequence": sequence}))
    # Include active targets already marked from the list. mark() only
    # returns the IDs whose marks changed this time.
    targets = {
        r.id for r in canonical_store.records
        if r.id in about and r.status == "active" and not forgotten.is_request(r)
    }
    marked = forgotten.mark(canonical_store, targets, at=said_at(request.metadata))
    if marked or not repeated:
        request.metadata[forgotten.MATCHED_FORGET] = bool(targets)


def _mark_repeated(
    runtime: RetainRuntime,
    canonical_store: CanonicalMemoryStoreState,
    memories: list[str],
    metadata: dict[str, Any],
    *,
    paraphrases: dict[str, str] | None = None,
) -> bool:
    """Marks what a message asks to forget and states in the same breath, just
    now or in the same words before. A late one leaves what the user said again
    or restored since. Returns whether there was any."""
    typed = said_at(metadata)
    repeats = [(fact, m) for fact in memories for m in memories if repeats_request(fact, m)]
    if not repeats:
        return False
    records = canonical_store.records
    matches = [
        (r.id, m) for r in records if r.status == "active"
        and (typed == float("-inf") or forgotten.stands_since(r) <= typed)
        for fact, m in repeats
        if r.id == (paraphrases or {}).get(fact) or runtime._is_duplicate(fact, [r])
    ]
    marked = forgotten.mark(canonical_store, {key for key, _ in matches}, at=typed)
    requests = {m for _, m in matches}
    for record in records:
        if record.status != "active" or not typed_by_user(record.metadata):
            continue
        if forgotten.is_request(record) and any(runtime._is_duplicate(m, [record]) for m in requests):
            record.metadata[forgotten.MATCHED_FORGET] = True
    return bool(marked)


def _like_typed(
    runtime: RetainRuntime, message: str, results: list[CandidateResult]
) -> set[str]:
    """Skink: ids of the candidates that resemble a sentence the user typed."""
    records = list({r.id: r for result in results for r, _ in result.ranked}.values())
    if not records:
        return set()
    likeness = runtime._likeness(same_thing.sentences(message), records)
    return {
        record.id
        for record, score in zip(records, likeness)
        if score >= same_thing.TYPED_FLOOR
    }


class RetainLifecycle:
    @staticmethod
    def _link_news(
        runtime: RetainRuntime,
        canonical_store: CanonicalMemoryStoreState,
        new: CanonicalMemoryRecord,
        alike: list[CanonicalMemoryRecord],
        *,
        ask: bool,
        sequence: int,
    ) -> tuple[bool, bool]:
        """Skink: keeps, on what the user just said, which earlier memories it
        is news about, so it can lead them at recall: those the model picks
        from the ones `alike`, if it's to be asked, and, for a request to
        forget someone, all that name them. Returns whether the model may be
        asked again, and whether a link question went unanswered."""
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
            return ask, False
        # A repeat keeps the original record, but the same-message exception
        # belongs to the message being processed, not the first request.
        new = canonical_store.records[position].model_copy(update={"sequence": sequence})
        named, perhaps = _named_by(canonical_store, new)
        about = _not_since(canonical_store, named, new)
        kept = _not_since(canonical_store, {record.id for record in alike}, new)
        alike = [record for record in alike if record.id in kept]
        if ask and alike:
            # In the order they were said: the model follows a story better than
            # a list by similarity. Facts from one message share a sequence
            # number, so this is the order of the store.
            ids = {record.id for record in alike}
            alike = [record for record in canonical_store.records if record.id in ids]
            try:
                with ai_history.showing((new.id, *(record.id for record in alike))):
                    picked = same_thing.judge_same_thing(
                        runtime.config.consolidation.llm_model,
                        new.content,
                        [record.content for record in alike],
                    )
                about |= {alike[i].id for i in picked}
            except Exception:
                # Fail open, as above: unlinked, it ranks by its own score.
                ask = False
        unanswered = not ask and any(record.id not in about for record in alike)
        # "Ann Arbor" isn't Ann. No model is shown what's forgotten already.
        still = _not_since(canonical_store, {record.id for record in perhaps} - about, new)
        # Keep the newer request's time for already forgotten names. Otherwise
        # a message typed between the two requests could bring one back.
        about.update(
            record.id for record in perhaps if record.id in still and forgotten.is_marked(record)
        )
        perhaps = [
            record
            for record in perhaps
            if record.id in still
            and not forgotten.is_marked(record)
            and (CHECKED_META_KEY in record.metadata or not CHECKED_ONLY.get())
        ][-same_thing.ASK_AT_MOST :]
        if ask and perhaps:
            try:
                with ai_history.showing((new.id, *(record.id for record in perhaps))):
                    same = same_thing.judge_same_name(
                        runtime.config.consolidation.llm_model,
                        new.content,
                        [record.content for record in perhaps],
                    )
                about |= {perhaps[i].id for i in same}
            except Exception:
                ask = False  # left as they were: hidden, nobody would know why
        record = canonical_store.records[position]
        canonical_store.records[position] = record.model_copy(
            update={"metadata": _news_metadata(canonical_store, record.metadata, about)}
        )
        return ask, unanswered or (bool(perhaps) and not ask)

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
        # Skink: from here on nothing sees a password or a card number the model
        # found, and nothing stores one (SKK-577).
        if judged is not None and judged.secrets:
            content = judged.cleaned(content)
        unjudged = isinstance(judged, RulesVerdict) and judged.unjudged
        if unjudged:
            # Without a model only a request that names someone does anything.
            earlier = [
                record.content
                for record in runtime._load_canonical_store().records
                if record.status == "active"
            ]
            named = [fact for fact in judged.facts if same_thing.names_who_is_forgotten(fact, earlier)]
            if not named:
                return RetainOutcome(
                    message=NOT_JUDGED,
                    status="skipped",
                    raw_write_count=0,
                    canonical_write_count=0,
                    stored_raw_count=len(runtime._load_raw_store().records),
                    stored_canonical_count=len(earlier),
                )
            judged = judged.model_copy(update={"facts": named})
            content = " ".join(named)
        typed_words = content
        if LATE.get():
            told = (judged.facts or [content]) if judged is not None and judged.keep else []
            asked = [fact for fact in told if fact.startswith(ASKED_TO_FORGET)]
            stated = [fact for fact in told if fact not in asked]
            store = runtime._load_canonical_store()
            new: list[str] = []
            # Only a model can tell what's a secret, and what's about the same.
            if not isinstance(judged, RulesVerdict) and runtime.config.dedup_strategy.enabled:
                there = _already_there(store, stated, metadata)
                new = [fact for fact in stated if fact not in there]
            # It may still bring back something it repeats, that was forgotten
            # before it. Then what it says of that goes on, to be told apart below.
            repeated = _repeats_forgotten(runtime, store, content, told)
            back = any(_said_since_forgotten(store, record, said_at(metadata)) for record in repeated)
            still_new = [
                fact for fact in stated if fact in new or (back and runtime._is_duplicate(fact, repeated))
            ]
            if not asked and not still_new:
                # Not in the raw store either: it may be what they forgot.
                return RetainOutcome(
                    message=TOO_LATE,
                    status="skipped",
                    raw_write_count=0,
                    canonical_write_count=0,
                    stored_raw_count=len(runtime._load_raw_store().records),
                    stored_canonical_count=len(runtime._load_canonical_store().records),
                )
            kept = [fact for fact in told if fact in asked or fact in still_new]
            judged = judged.model_copy(update={"facts": kept})
            if kept != told:
                content = " ".join(kept)
        # A kept message becomes the facts the model wrote from it, each a
        # memory of its own pointing back to the message; without facts, the
        # message itself is the memory.
        facts = judged.facts if judged is not None and judged.keep else []
        memories = facts or [content]
        if typed_by_user(metadata):
            canonical_store = runtime._load_canonical_store()
            repeated = _repeats_forgotten(runtime, canonical_store, content, memories)
            # Left out only if all it says is forgotten since. One that says
            # more is saved, and so is one that can bring any of it back or
            # that asks to forget something. Capitals count here: they can make
            # it another address.
            same_words = {record.content.strip() for record in repeated}
            if (
                (content.strip() in same_words or all(memory.strip() in same_words for memory in memories))
                and not any(memory.startswith(ASKED_TO_FORGET) for memory in memories)
                and not any(
                    _said_since_forgotten(canonical_store, record, said_at(metadata))
                    for record in repeated
                )
            ):
                return RetainOutcome(
                    message=TOO_LATE,
                    status="skipped",
                    raw_write_count=0,
                    canonical_write_count=0,
                    stored_raw_count=len(runtime._load_raw_store().records),
                    stored_canonical_count=len(canonical_store.records),
                )

        # Candidate lookup runs before either store is touched, so an
        # embedding failure here leaves both stores untouched.
        now = datetime.now(timezone.utc)
        canonical_store = runtime._load_canonical_store()
        # A passive visit must not ask a model to compare similar memories.
        # Keep one copy of an identical observation, even outside the normal
        # comparison window. Revisiting cannot undo the person's Forget.
        provenance = metadata.get("skink/provenance") or {}
        observed = metadata.get(BROWSING_META_KEY) is True and provenance.get("source") == "observed"
        stay = observed and VISITS_META_KEY in metadata
        # The title belongs only to the canonical view. Don't leave yesterday's
        # title in the raw event, or use it as the identity of the site.
        title = None
        if stay:
            metadata = metadata.copy()
            title = metadata.pop("skink/frontTitle", None)
        if observed:
            for index, record in enumerate(canonical_store.records):
                earlier = record.metadata.get("skink/provenance") or {}
                if (
                    record.status == "active"
                    and record.metadata.get(BROWSING_META_KEY) is True
                    and earlier.get("source") == "observed"
                    and earlier.get("site") == provenance.get("site")
                    and stay == (VISITS_META_KEY in record.metadata)
                    and (stay or record.content == content)
                ):
                    if stay and not forgotten.is_marked(record):
                        # Keep identity and the original evidence. Only the canonical
                        # observation accumulates local days; no new raw event.
                        visits = record.metadata[VISITS_META_KEY]
                        at = provenance["at"]
                        days = {value[:10]: value for value in visits}
                        days.setdefault(at[:10], at)
                        latest = [days[day] for day in sorted(days)[-30:]]
                        # A first title can arrive after a subpage visit. Only
                        # a fresh day's first stay may replace an existing one.
                        words = record.content
                        if title and (words == content or at[:10] > visits[-1][:10]):
                            words = f"{content} {title}"
                        if latest != visits or words != record.content:
                            canonical_store.records[index] = record.model_copy(update={
                                "metadata": {**record.metadata, VISITS_META_KEY: latest}, "content": words,
                            })
                            if words != record.content:
                                runtime._forget_embeddings([record.content], canonical_store.records)
                            runtime._save_canonical_store(canonical_store)
                            return RetainOutcome(
                                message="Updated visit.", status="success", raw_write_count=0,
                                canonical_write_count=1, stored_raw_count=len(runtime._load_raw_store().records),
                                stored_canonical_count=len(canonical_store.records),
                            )
                    return RetainOutcome(
                        message="Already observed.", status="skipped", raw_write_count=0,
                        canonical_write_count=0, stored_raw_count=len(runtime._load_raw_store().records),
                        stored_canonical_count=len(canonical_store.records),
                    )
        dedup_enabled = runtime.config.dedup_strategy.enabled and not observed
        dedup_records = (
            runtime._windowed_active_canonical_records(
                canonical_store.records,
                now=now,
            )
            if dedup_enabled
            else []
        )
        # Skink: no model is shown a forgotten memory, so in other words it's
        # saved as a new one. A request to forget isn't compared with earlier
        # ones either. They resemble each other whatever they're about, and can
        # hold what the user least wants repeated.
        comparable = [record for record in dedup_records if not forgotten.is_marked(record)]
        typed = typed_by_user(metadata)
        requests = [typed and memory.startswith(ASKED_TO_FORGET) for memory in memories]
        others = (
            [record for record in comparable if not forgotten.is_request(record)]
            if any(requests)
            else comparable
        )
        candidate_results = [
            runtime._candidate_records(memory, others if request else comparable, now=now)
            if dedup_enabled
            else CandidateResult(records=[], top_score=None)
            for memory, request in zip(memories, requests)
        ]
        like_typed = _like_typed(runtime, typed_words, candidate_results) if typed else set()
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
            if message != NOT_JUDGED_BUT_FORGOT:  # that one is judged again
                _about_to_save(raw_record.id, False, message)
            # What isn't projected can't be recalled. Clearing browsing
            # history also removes the corresponding raw records.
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

        def not_judged() -> RetainOutcome:
            # Nothing is saved yet, so the client can send it again.
            kept = runtime._load_canonical_store().records
            if dedup_enabled:
                runtime._forget_embeddings(memories, kept)
            return RetainOutcome(
                message=NOT_JUDGED,
                status="skipped",
                raw_write_count=0,
                canonical_write_count=0,
                stored_raw_count=len(raw_store.records),
                stored_canonical_count=len(kept),
            )

        if judged is not None and not judged.keep:
            return raw_only(SAYS_NOTHING)

        # Skink: repeating what a page or a conversation said makes it the user's.
        known = (
            [record for record in dedup_records if _untrusted_kind(record) is None]
            if typed_by_user(raw_record.metadata)
            else dedup_records
        )
        repeated_ids = {
            record.id for record in known if any(runtime._is_duplicate(m, [record]) for m in memories)
        }
        model_enabled = not isinstance(judged, RulesVerdict)
        model_answers = model_enabled
        checked = judged is not None and model_answers and not judged.secrets

        def link_news(record: CanonicalMemoryRecord, alike: list[CanonicalMemoryRecord]) -> None:
            nonlocal model_answers, unjudged
            model_answers, unanswered = self._link_news(
                runtime, canonical_store, record, alike, ask=model_answers, sequence=raw_record.sequence
            )
            # Keep any links we could make, but leave the message ID open if
            # a forget still needs an answer. Ordinary news can stay unlinked.
            if model_enabled and unanswered and forgotten.is_request(record):
                unjudged = True
        unchecked = {
            record.id
            for record in canonical_store.records
            if CHECKED_META_KEY not in record.metadata
        }

        def shown_with(index: int) -> set[str]:
            """Skink: ids of all that a model may be shown to compare with
            this memory."""
            ranked = candidate_results[index].ranked
            shown = like_typed | {
                record.id for record, score in ranked if score >= same_thing.FACT_FLOOR
            }
            # In another language a request to forget resembles nothing, so what
            # it names is compared, without the words all requests share.
            if requests[index] and ranked:
                alike = [record for record, _ in ranked]
                likeness = runtime._likeness([memories[index].removeprefix(ASKED_TO_FORGET)], alike)
                if max(likeness) >= same_thing.NAMED_FLOOR:
                    shown.add(alike[likeness.index(max(likeness))].id)
            return shown - unchecked if CHECKED_ONLY.get() else shown

        def ask_about(
            index: int, shown: set[str], superseded_ids: list[str]
        ) -> list[CanonicalMemoryRecord]:
            return [
                record
                for record, score in candidate_results[index].ranked
                if score >= same_thing.ASK_FLOOR
                and record.id in shown
                and record.id not in superseded_ids
                and record.id not in repeated_ids
            ][: same_thing.ASK_AT_MOST]

        # Skink: said again, a memory is the newest thing the user said.
        said_again = False
        if checked:
            # And it has been checked now. Its old message hasn't.
            judged_as = {_normalized_text(memory): memory for memory in memories}
            said = said_at(raw_record.metadata)
            for position, record in enumerate(canonical_store.records):
                words = judged_as.get(_normalized_text(record.content))
                if record.id in repeated_ids & unchecked and words is not None:
                    # Capitals can make it another address, so an older message
                    # doesn't change the words said since. It's still one the
                    # memory came from, to be left out if that is forgotten.
                    if float("-inf") < said < forgotten.stands_since(record):
                        words = record.content
                    metadata = {**record.metadata, CHECKED_META_KEY: True}
                    metadata.pop(DERIVED_FROM_META_KEY, None)
                    if facts:
                        metadata[DERIVED_FROM_META_KEY] = {"content": content}
                    canonical_store.records[position] = record.model_copy(
                        update={"content": words, "metadata": metadata}
                    )
                    unchecked.remove(record.id)
                    said_again = True
        still_forgotten: set[int] = set()
        said_here = set(repeated_ids)
        if typed_by_user(raw_record.metadata):
            # And no longer forgotten, whoever said it first.
            again = [
                record
                for record in canonical_store.records
                if record.status == "active"
                and forgotten.is_marked(record)
                and (
                    any(runtime._is_duplicate(memory, [record]) for memory in memories)
                    # The same message, which the model may write up differently.
                    or not any(requests)
                    and content != CUT
                    and (record.metadata.get(DERIVED_FROM_META_KEY) or {}).get("content") == content
                )
            ]
            said_again = bool(again)
            said_here.update(record.id for record in again)
            since = [
                record.id
                for record in again
                if _said_since_forgotten(canonical_store, record, said_at(raw_record.metadata))
            ]
            # Apply the same ordering to projection as to restoration. A
            # delayed message can contain new facts alongside an old one,
            # even one observed on a page and therefore absent from known.
            # As in the whole-message check, case can distinguish addresses.
            blocked = {r.content.strip() for r in again if r.id not in since}
            still_forgotten = {
                index for index, words in enumerate(memories)
                if not requests[index] and words.strip() in blocked
            }
            restored = set(forgotten.clear(canonical_store, since))
            asked_again: list[CanonicalMemoryRecord] = []
            for position, record in enumerate(canonical_store.records):
                said, before = said_at(raw_record.metadata), said_at(record.metadata)
                # The same time: a request kept before a model could judge it.
                if record.id in repeated_ids | restored and (
                    said > before or (said == before and forgotten.is_request(record))
                ):
                    provenance = raw_record.metadata["skink/provenance"]
                    metadata = {**record.metadata, "skink/provenance": provenance}
                    canonical_store.records[position] = record.model_copy(
                        update={"metadata": metadata}
                    )
                    said_again = True
                    if record.id in repeated_ids and forgotten.is_request(record):
                        asked_again.append(record)
            # Asked again: also about what was said since. Only now that all this
            # message says again has its time: that isn't what it asks to forget.
            for record in asked_again:
                index = next(i for i, m in enumerate(memories) if runtime._is_duplicate(m, [record]))
                link_news(record, ask_about(index, shown_with(index), []))
                _mark_forgotten(canonical_store, record.id, raw_record.sequence, repeated=True)
            # Nothing was compared with it while it was forgotten, so a request
            # typed since can be about it too, without being linked to it.
            newer = _newer(canonical_store, raw_record.metadata) if LATE.get() else []
            for record in [r for r in canonical_store.records if r.id in restored]:
                try:
                    _meet_what_came_since(
                        runtime,
                        canonical_store,
                        record,
                        [r for r in newer if r.id not in restored],
                        typed_words,
                        self.similarity_floor,
                        must_keep=any(requests),
                        brought_back=True,
                    )
                except _NobodyCanTell:
                    return not_judged()
        if judged is not None and model_enabled:
            ai_history.note_seen(said_here)  # in this message
        # Skink: this message holds their words too. It's left out with them
        # once they're forgotten, whatever else it says.
        for position, record in enumerate(canonical_store.records):
            if record.id in said_here:
                sources = [*(record.metadata.get(SOURCES_META_KEY) or []), raw_record.id]
                canonical_store.records[position] = record.model_copy(
                    update={"metadata": {**record.metadata, SOURCES_META_KEY: sources}}
                )
        # On an unfinished mixed message, compare new wording with facts
        # already saved from that message, not merely with the nearest match.
        # Provenance alone isn't enough: the next extraction can find a fact
        # the first one missed. Don't show marked or unchecked memories to a
        # model that wouldn't see them in the ordinary comparison.
        retry_facts = dedup_enabled and any(requests) and not LATE.get() and model_enabled
        prior_ids = {record.id for record in canonical_store.records} if retry_facts else set()
        projected = [
            (index, memory, candidate_result)
            for index, (memory, candidate_result) in enumerate(zip(memories, candidate_results))
            if index not in still_forgotten
            and not (dedup_enabled and runtime._is_duplicate(memory, known))
        ]
        if not projected:
            marked = typed and _mark_repeated(runtime, canonical_store, memories, raw_record.metadata)
            if marked or said_again or said_here:
                # Not noted for the turn's ID yet: done again, this is the same.
                runtime._save_canonical_store(canonical_store)
            return raw_only(
                NOT_JUDGED_BUT_FORGOT
                if unjudged
                else "Memory already exists; skipping duplicate canonical projection."
            )

        newer = _newer(canonical_store, raw_record.metadata) if LATE.get() else []
        newer_ids = {record.id for record in newer}
        superseded_ids: list[str] = []
        consolidation_reason: str | None = None
        paraphrases: dict[str, str] = {}
        for index, memory, candidate_result in projected:
            canonical_record = runtime._canonical_projector.project(raw_record)
            if title:
                canonical_record = canonical_record.model_copy(update={"content": f"{content} {title}"})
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
            metadata = {**canonical_record.metadata, SOURCES_META_KEY: [raw_record.id]}
            if checked:
                metadata[CHECKED_META_KEY] = True
            canonical_record = canonical_record.model_copy(update={"metadata": metadata})
            if newer_ids:
                # Where it would be had it arrived in time.
                place = 1 + max(
                    (i for i, r in enumerate(canonical_store.records) if r.id not in newer_ids),
                    default=-1,
                )
                canonical_store.records.insert(place, canonical_record)
            else:
                canonical_store.records.append(canonical_record)

            shown = shown_with(index)
            # Neither replaces the other: a request, and what it names.
            closest, closeness = next(
                (
                    (record, score)
                    for record, score in candidate_result.ranked
                    if not forgotten.is_request(record) and record.id not in newer_ids
                ),
                (None, 0.0),
            )

            saved = []
            if prior_ids and not requests[index]:
                saved = [
                    record for record in canonical_store.records
                    if record.id in prior_ids and record.id not in repeated_ids
                    and record.status == "active"
                    and not forgotten.is_request(record)
                    and not forgotten.is_marked(record)
                    and _said_in(record.metadata, raw_record.metadata)
                    and (not CHECKED_ONLY.get() or (checked and record.id not in unchecked))
                ]
            config = runtime.config.consolidation
            verdict = None
            retried = None
            if saved:
                likeness = runtime._likeness([memory], saved)
                retried = saved[likeness.index(max(likeness))]
                judged_group = [canonical_record, retried]
                try:
                    answer = consolidation.judge_cluster(
                        config.model_copy(update={"cluster_system_prompt": _RETRY_COMPARISON}),
                        judged_group,
                    )
                except Exception:
                    # No answer here doesn't stand in for a refusal of the
                    # separate question about the request to forget.
                    pass
                else:
                    if (
                        answer.relationship in ("duplicate", "conflict")
                        and answer.canonical_id in (canonical_record.id, retried.id)
                    ):
                        verdict = answer
            retry_match = verdict is not None
            # A different fact can still repeat or correct an older memory.
            # Don't ask about the same pair twice.
            if (
                not retry_match and dedup_enabled and not requests[index]
                and closest is not None and (retried is None or closest.id != retried.id)
                and closeness >= self.similarity_floor and closest.id in shown
                and closest.id not in superseded_ids and closest.id not in repeated_ids
            ):
                judged_group = [canonical_record, closest]
                try:
                    verdict = consolidation.judge_cluster(config, judged_group)
                except Exception:
                    model_answers = False
            # Skink: a verdict for the older memory would hide what the user
            # just said, so both stay. What they ask to forget in the same
            # breath replaces nothing: "Forget that I live in Harrow."
            if (
                verdict is not None
                and verdict.relationship == "conflict"
                and (
                    verdict.canonical_id != canonical_record.id
                    or any(repeats_request(memory, m) for m in memories)
                )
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
                if (
                    retry_match and verdict.relationship == "duplicate"
                    and canonical_record.id in verdict_outcome.superseded_ids
                ):
                    paraphrases[memory] = judged_group[1].id
            if typed_by_user(canonical_record.metadata):
                link_news(canonical_record, ask_about(index, shown, superseded_ids))
                _mark_forgotten(canonical_store, canonical_record.id, raw_record.sequence)
            # What the message itself asks to forget is marked below, and shown
            # to no model.
            if (
                LATE.get()
                and not requests[index]
                and not any(repeats_request(memory, m) for m in memories)
            ):
                now_there = [r for r in canonical_store.records if r.id in newer_ids]
                try:
                    _meet_what_came_since(
                        runtime,
                        canonical_store,
                        canonical_record,
                        now_there,
                        typed_words,
                        self.similarity_floor,
                        # The client gives up after a few tries, and a request
                        # to forget mustn't be lost with the rest.
                        must_keep=any(requests),
                    )
                except _NobodyCanTell:
                    return not_judged()
            # Marks it as unchecked so consolidate() knows to compare it later.
            if not observed:
                canonical_store.pending_consolidation_ids.append(canonical_record.id)

        # Skink: a fact folded into a memory that a later fact of this message
        # then replaced would be lost with it.
        for position, record in enumerate(canonical_store.records):
            if record.id in superseded_ids and record.superseded_by in superseded_ids:
                canonical_store.records[position] = record.model_copy(
                    update={"status": "active", "superseded_by": None, "consolidation_reason": None}
                )
                superseded_ids.remove(record.id)

        if typed:
            _mark_repeated(runtime, canonical_store, memories, raw_record.metadata, paraphrases=paraphrases)
        raw_store.records.append(raw_record)
        message = NOT_JUDGED_BUT_FORGOT if unjudged else "Successfully saved to memory."
        if not unjudged:
            _about_to_save(raw_record.id, True, message)
        runtime._save_raw_store(raw_store)
        runtime._save_canonical_store(canonical_store)

        return RetainOutcome(
            message=message,
            status="success",
            raw_write_count=1,
            canonical_write_count=len(projected),
            stored_raw_count=len(raw_store.records),
            stored_canonical_count=len(canonical_store.records),
            temporal_result=temporal_result,
            superseded_ids=superseded_ids,
            consolidation_reason=consolidation_reason,
        )
