"""Asking Skink to forget something marks what it's about (SKK-578).

Nothing is destroyed or hidden: recall still gives it, marked, and saying it
again clears the mark. Everyone here is made up, and the models are scripted.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from skink_memory.engine import consolidation, keep, recall_strategies, same_thing
from skink_memory.engine.consolidation import ConsolidationVerdict
from skink_memory.engine.design.retain import lifecycle as retain_lifecycle
from skink_memory.engine.forgotten import FORGOTTEN_META_KEY
from skink_memory.engine.keep import LATE, KeepJudgeConfig, KeepVerdict, RulesVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem
from skink_memory.memory_list import LIST_REQUEST, MemoryList
from skink_memory.omp_exchange import export_bundle, import_bundle
from skink_memory.server import _handle_recall

PARTY = "Julie is going to Tom's party."
FORGET_JULIE = "The user asked to forget Julie."
JOB = "The user is looking for a new job."
BANK = "The user has an interview at a bank."
SISTER = "The user's sister lives in Porto."
FORGET_JOB = "The user asked to forget their job search."


class Memory:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.about: dict[str, set[str]] = {FORGET_JOB: {JOB, BANK}}
        self.day = 0
        self.engine = MilaMemMemorySystem(
            config=MilaMemConfig(
                name="forget",
                raw_store_path=str(folder / "raw.json"),
                canonical_store_path=str(folder / "canonical.json"),
                recall_strategy={"kind": "semantic"},
                retain_judge_similarity_floor=0.6,
            ),
            storage_dir=folder,
        )

    def judge(self, llm_model: str, new: str, earlier: list[str]) -> list[int]:
        return [i for i, content in enumerate(earlier) if content in self.about.get(new, ())]

    def say(self, *contents: str, source: str = "user_turn") -> None:
        for content in contents:
            self.day += 1
            provenance = {"source": source, "at": f"2026-11-{self.day:02d}T00:00:00Z"}
            self.engine.retain(content, metadata={"skink/provenance": provenance})
            # Marked right after it was typed, not on the day this test runs.
            store = self.engine._load_canonical_store()
            for record in store.records:
                mark = record.metadata.get(FORGOTTEN_META_KEY)
                if mark and not mark["at"].startswith("2026-11-"):
                    mark["at"] = f"2026-11-{self.day:02d}T00:00:01Z"
            self.engine._save_canonical_store(store)

    def recalled(self) -> dict[str, bool]:
        """Each memory recall gives, and whether it's marked."""
        found = [json.loads(text) for text, _ in self.engine.recall_scored("anything?", 10)]
        return {m["content"]: FORGOTTEN_META_KEY in m["metadata"] for m in found}


@pytest.fixture
def memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Memory:
    memory = Memory(tmp_path)
    # Everything is alike, so only the scripted model tells memories apart.
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts]
    )
    monkeypatch.setattr(same_thing, "judge_same_thing", memory.judge)
    # Says the newer memory replaces the older one, whatever they are.
    monkeypatch.setattr(
        consolidation,
        "judge_cluster",
        lambda config, records: ConsolidationVerdict(
            relationship="conflict" if "asked to forget" in records[0].content else "related",
            canonical_id=records[0].id,
        ),
    )
    return memory


def matched(memory: Memory) -> set[str]:
    hits = _handle_recall(memory.engine, {"query": "anything?", "top_k": 10})["memories"]
    return {hit["content"] for hit in hits if hit.get("matched_forget") is True}


def test_request_about_a_fact_already_forgotten_in_the_list(memory: Memory) -> None:
    memory.say(PARTY)
    listed = MemoryList(memory.folder)
    assert listed.forget(listed.list()["memories"][0]["id"])["forgotten"]
    # Put the list request on the fixture clock too, before the restatement.
    store = memory.engine._load_canonical_store()
    [request] = [r for r in store.records if r.content == LIST_REQUEST]
    request.metadata["skink/provenance"]["at"] = "2026-11-01T12:00:00Z"
    memory.engine._save_canonical_store(store)
    memory.say(FORGET_JULIE)
    assert memory.recalled() == {PARTY: True, FORGET_JULIE: False}
    assert matched(memory) == {FORGET_JULIE}
    memory.say(PARTY)
    assert memory.recalled()[PARTY] is False
    assert matched(memory) == {FORGET_JULIE}


def test_only_a_request_that_marked_a_fact_stays_out_after_restatement(memory: Memory) -> None:
    memory.say(JOB, FORGET_JOB, FORGET_JULIE)
    assert matched(memory) == {FORGET_JOB}  # Julie has no match: keep the warning
    memory.say(JOB)
    assert memory.recalled() == {JOB: False, FORGET_JOB: False, FORGET_JULIE: False}
    assert matched(memory) == {FORGET_JOB}
    memory.say(PARTY, FORGET_JULIE)
    assert matched(memory) == {FORGET_JOB, FORGET_JULIE}


@pytest.mark.parametrize("case", ["matched", "unmatched", "legacy", "edited", "observed"])
def test_typed_forget_recall_after_import(
    memory: Memory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    person = "Julie" if case in {"matched", "legacy"} else "Nora"
    request = f"The user asked to forget {person}."
    typed = f"Forget {person}"
    monkeypatch.setattr(
        retain_lifecycle, "judge_keep",
        lambda content, config: KeepVerdict(keep=True, facts=[{PARTY: PARTY, typed: request}[content]]),
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say(PARTY, typed)
    if case in {"edited", "observed"}:
        # There really is a forgotten memory, but it has nothing to do with Nora.
        listed = MemoryList(memory.folder)
        [party] = listed.list()["memories"]
        assert listed.forget(party["id"])["forgotten"]

    def hits(store: Memory) -> dict:
        recalled = _handle_recall(store.engine, {"query": person, "top_k": 10})
        return {hit["content"]: hit for hit in recalled["memories"]}

    def eligible(found: dict) -> set[str]:
        # The automatic recall consumer withholds either kind of marked hit.
        return {
            text for text, hit in found.items()
            if not (hit.get("forgotten") or hit.get("matched_forget"))
        }

    expected = {PARTY, request} if case == "unmatched" else {request}
    before = set() if case in {"matched", "legacy"} else expected
    assert eligible(hits(memory)) == before
    bundle = export_bundle(memory.folder)
    objects = {obj["body"]: obj for obj in bundle["memories"]}
    exported_request = objects[request]
    metadata = exported_request["skink.milamem"]["canonical"]["metadata"]
    if case == "legacy":
        metadata.pop("skink/matched_forget")
    if case == "observed":
        exported_request["skink.provenance"]["source"] = "observed"
    if case in {"edited", "observed"}:
        exported_request["skink.matched_forget"] = True  # not an export field
        metadata["skink/matched_forget"] = 1 if case == "edited" else True
        metadata["skink/news_about"] = [objects[PARTY]["skink.milamem"]["canonical"]["id"]]
        metadata["skink/forget_reason"] = "A note planted in the export."

    restored = Memory(tmp_path / "restored")
    receipt = import_bundle(json.loads(json.dumps(bundle)), restored.folder)
    assert [entry["outcome"] for entry in receipt] == ["accepted"] * len(bundle["memories"])
    found = hits(restored)
    assert request in found  # A missing recall hit would not prove the guard works.
    assert bool(found[PARTY].get("forgotten")) == (case != "unmatched")
    assert eligible(found) == (set() if case == "matched" else expected)
    [local] = [r for r in restored.engine._load_canonical_store().records if r.content == request]
    assert "skink/news_about" not in local.metadata
    assert "skink/forget_reason" not in local.metadata


@pytest.mark.parametrize("case", ["previous_import", "local_copy", "two_empty_stores"])
def test_typed_forget_when_the_destination_may_already_know_the_fact(
    memory: Memory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    def move(source: Memory, target: Memory) -> list[str]:
        bundle = json.loads(json.dumps(export_bundle(source.folder)))
        return [entry["outcome"] for entry in import_bundle(bundle, target.folder)]

    memory.say(PARTY)
    target = Memory(tmp_path / "target")
    if case == "previous_import":
        assert move(memory, target) == ["accepted"]
    if case == "local_copy":
        target.say(PARTY)

    monkeypatch.setattr(
        retain_lifecycle, "judge_keep",
        lambda content, config: KeepVerdict(keep=True, facts=[{"Forget Julie": FORGET_JULIE}[content]]),
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say("Forget Julie")
    assert matched(memory) == {FORGET_JULIE}

    outcomes = ["unchanged", "accepted"] if case == "previous_import" else ["accepted", "accepted"]
    assert move(memory, target) == outcomes
    if case == "two_empty_stores":
        restored = Memory(tmp_path / "third")
        assert move(target, restored) == ["accepted", "accepted"]
        target = restored

    hits = _handle_recall(target.engine, {"query": "Julie", "top_k": 10})["memories"]
    [request] = [hit for hit in hits if hit["content"] == FORGET_JULIE]
    old_fact_available = any(hit["content"] == PARTY and not hit.get("forgotten") for hit in hits)
    assert old_fact_available == (case != "two_empty_stores")
    assert bool(request.get("matched_forget")) == (case == "two_empty_stores")


def test_old_requests_need_a_link_to_a_still_marked_fact(memory: Memory) -> None:
    memory.say(JOB, FORGET_JOB, FORGET_JULIE)
    store = memory.engine._load_canonical_store()
    for record in store.records:
        record.metadata.pop("skink/matched_forget", None)
    memory.engine._save_canonical_store(store)
    assert matched(memory) == {FORGET_JOB}
    assert all("skink/matched_forget" not in r.metadata for r in memory.engine._load_canonical_store().records)
    memory.say(FORGET_JOB)  # repeating an old request needn't mark the fact twice
    assert matched(memory) == {FORGET_JOB}
    memory.say(JOB)
    assert not matched(memory)


def test_what_a_request_is_about_is_marked_and_still_recalled(memory: Memory) -> None:
    memory.say(JOB, SISTER, BANK, FORGET_JOB)
    assert memory.recalled() == {JOB: True, BANK: True, SISTER: False, FORGET_JOB: False}


def test_someone_named_is_marked_without_a_model(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_model(*_: object) -> list[int]:
        raise RuntimeError("no client model")

    monkeypatch.setattr(same_thing, "judge_same_thing", no_model)
    memory.say(PARTY, SISTER, FORGET_JULIE)
    assert memory.recalled() == {PARTY: True, SISTER: False, FORGET_JULIE: False}


ARBOR, SMITH = "The user lives in Ann Arbor.", "Ann Smith is the user's dentist."
AUNT, FORGET_ANN = "The user visits Aunt Ann on Sundays.", "The user asked to forget Ann."


def test_a_marked_longer_name_keeps_the_newer_forget_time(memory: Memory) -> None:
    def say(day: int, words: str) -> str:
        source = {"source": "user_turn", "at": f"2026-11-{day:02d}T00:00:00Z"}
        return memory.engine.retain(words, metadata={"skink/provenance": source})

    say(1, SMITH)
    say(5, "The user asked to forget Ann Smith.")
    assert memory.recalled()[SMITH]
    say(20, FORGET_ANN)
    # Another chat may not know its message is late.
    assert say(10, SMITH).startswith("Too late")
    assert memory.recalled()[SMITH]
    say(21, SMITH)
    assert not memory.recalled()[SMITH]


def test_neither_judge_sees_a_marked_longer_name(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> None:
    memory.say(SMITH, "The user asked to forget Ann Smith.", ARBOR)
    assert memory.recalled()[SMITH]
    seen = {"general": [], "name": []}

    def judge(which, earlier):
        seen[which].extend(earlier)
        return []

    monkeypatch.setattr(same_thing, "judge_same_thing", lambda _, new, earlier: judge("general", earlier))
    monkeypatch.setattr(same_thing, "judge_same_name", lambda _, new, earlier: judge("name", earlier))
    memory.say(FORGET_ANN)
    assert seen == {"general": [ARBOR], "name": [ARBOR]}
    assert not memory.recalled()[ARBOR]


@pytest.mark.parametrize("answers", [True, False])
def test_part_of_a_longer_name_is_left_to_the_model(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, answers: bool
) -> None:
    shown = []

    def same_name(_model: str, new: str, earlier: list[str]) -> list[int]:
        shown.append((new, earlier))
        if not answers:
            raise RuntimeError("no client model")
        return [i for i, content in enumerate(earlier) if content != ARBOR]

    monkeypatch.setattr(same_thing, "judge_same_name", same_name, raising=False)
    alone = "Ann plays chess."
    memory.say(ARBOR, SMITH, AUNT, alone, SISTER, FORGET_ANN)
    assert memory.recalled() == {
        ARBOR: False, SMITH: answers, AUNT: answers, alone: True, SISTER: False, FORGET_ANN: False,
    }
    assert shown == [(FORGET_ANN, [ARBOR, SMITH, AUNT])]


@pytest.mark.parametrize(
    "content, alone",
    [
        ("The user lives in Ann Arbor. Ann likes tea.", True),
        ("The user went to Paris. Ann called.", True),
        ("The user met Ann. She likes tea.", True),
        ("The user's vet is Dr. Ann.", True),
        ("The user's vet is Dr. Ann Lee.", False),
        ("The user's aunt is Mary Ann.", False),
        ("The user lives in Ann Arbor.", False),
    ],
)
def test_the_end_of_a_sentence_isnt_part_of_a_name(content: str, alone: bool) -> None:
    assert same_thing.names_who_is_forgotten(FORGET_ANN, [content]) == ([0] if alone else [])
    assert same_thing.may_name_who_is_forgotten(FORGET_ANN, [content]) == ([] if alone else [0])


def test_an_online_model_isnt_shown_an_unchecked_longer_name(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        same_thing, "judge_same_name", lambda *_: pytest.fail("shown"), raising=False
    )
    token = keep.CHECKED_ONLY.set(True)
    try:
        memory.say(ARBOR, FORGET_ANN)
    finally:
        keep.CHECKED_ONLY.reset(token)
    assert memory.recalled()[ARBOR] is False


def test_forgetting_one_mr_leaves_the_others(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    pike, lee = "Mr. Pike is the user's boss.", "Mr. Lee is the user's dentist."
    asked = "The user asked to forget Mr. Pike."
    facts = {"My boss is Mr. Pike.": [pike], "My dentist is Mr. Lee.": [lee], "Forget Mr. Pike.": [asked]}
    monkeypatch.setattr(
        keep, "_verdict", lambda content, config: KeepVerdict(keep=True, facts=facts[content])
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say(*facts)
    assert memory.recalled() == {pike: True, lee: False, asked: False}


DEBT = "The user is in debt."
FORGET_DEBT = "The user asked to forget that they're in debt."


@pytest.fixture
def written(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """What the model writes down for each message; judge_keep does the rest."""
    facts: dict[str, list[str]] = {}
    monkeypatch.setattr(
        keep, "_verdict", lambda content, config: KeepVerdict(keep=True, facts=facts[content])
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    return facts


def test_request_repeats_a_fact_already_forgotten_in_the_list(memory: Memory, written) -> None:
    written.update({"I'm in debt.": [DEBT], "Forget that I'm in debt.": [DEBT]})
    memory.say("I'm in debt.")
    listed = MemoryList(memory.folder)
    assert listed.forget(listed.list()["memories"][0]["id"])["forgotten"]
    memory.say("Forget that I'm in debt.")
    assert memory.recalled() == {DEBT: True, FORGET_DEBT: False}
    assert matched(memory) == {FORGET_DEBT}


@pytest.mark.parametrize("before", [[], ["I'm in debt."]])
def test_what_the_request_itself_states_is_marked(memory: Memory, written, before) -> None:
    """The model often writes "The user is in debt." for "Forget that I'm in debt.",
    and no request; ours is added. It was a memory like any other, and took the mark
    off the same one from before."""
    written.update({"I'm in debt.": [DEBT], "Forget that I'm in debt.": [DEBT]})
    memory.say(*before, "Forget that I'm in debt.")
    assert memory.recalled() == {DEBT: True, FORGET_DEBT: False}
    assert matched(memory) == {FORGET_DEBT}
    memory.say("Forget that I'm in debt.")
    assert memory.recalled() == {DEBT: True, FORGET_DEBT: False}
    written["I'm in debt again."] = [DEBT]
    memory.say("I'm in debt again.")
    assert memory.recalled() == {DEBT: False, FORGET_DEBT: False}
    assert matched(memory) == {FORGET_DEBT}


@pytest.mark.parametrize(
    ("message", "news"),
    [
        ("Forget that Omar owes me money, I owe him money.", "The user owes Omar money."),
        ("Forget that I want to move to Leith. I moved to Leith.", "The user moved to Leith."),
        ("Forget that I used to live in Leith. I live in Leith.", "The user lives in Leith."),
        ("Forget that I stopped taking pills. I take pills.", "The user takes pills."),
        ("Forget that Karl's brother owes me money. Karl owes me money.", "Karl owes the user money."),
        ("Forget that Karl is Ruth's dentist, he's my dentist.", "The user's dentist is Karl."),
        ("Forget that I'm not allergic to nuts, I am allergic.", "The user is allergic to nuts."),
        ("Forget that I don't eat meat. I eat meat now.", "The user eats meat."),
        ("Forget that I no longer work at Acme. I do work at Acme.", "The user works at Acme."),
        ("Forget that my name is Ann, it's Anne.", "The user's name is Anne."),
        ("Forget that my dentist is Jon. My dentist is Jones.", "The user's dentist is Jones."),
        ("Forget that I live in New York, it's York.", "The user lives in York."),
        ("Forget Karl and I moved to Leith.", "The user moved to Leith."),
        ("Forget that I'm moving to Leith, I moved there already.", "The user moved to Leith."),
        ("Forget that I work at Acme. I worked at Acme.", "The user worked at Acme."),
        ("Forget that I'm married, I was married.", "The user was married."),
        ("Forget that I was pregnant. I'm pregnant.", "The user is pregnant."),
        ("Forget that I have a dog, I had a dog.", "The user had a dog."),
        ("Forget that I take vitamin D, I take vitamin A.", "The user takes vitamin A."),
        ("Forget my old job. My new job is at Acme.", "The user's new job is at Acme."),
    ],
)
def test_news_in_the_same_words_is_not_marked(memory: Memory, written, message, news) -> None:
    written[message] = [news]
    memory.say(message)
    assert memory.recalled()[news] is False


def test_what_is_to_be_forgotten_replaces_nothing(
    memory: Memory, written, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model that compares them says the newer one is right."""
    leith, harrow = "The user lives in Leith.", "The user lives in Harrow."
    monkeypatch.setattr(
        consolidation,
        "judge_cluster",
        lambda config, records: ConsolidationVerdict(relationship="conflict", canonical_id=records[0].id),
    )
    written.update({"I live in Leith.": [leith], "Forget that I live in Harrow.": [harrow]})
    memory.say("I live in Leith.", "Forget that I live in Harrow.")
    assert memory.recalled() == {
        leith: False,
        harrow: True,
        "The user asked to forget that they live in Harrow.": False,
    }


def test_saying_it_again_clears_the_mark(memory: Memory) -> None:
    memory.say(JOB, BANK, FORGET_JOB, JOB)
    assert memory.recalled() == {JOB: False, BANK: True, FORGET_JOB: False}


def test_typing_the_same_message_again_clears_the_mark(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also when the model writes it up in other words this time."""
    told, both = "Julie's off to Tom's do", "forget Julie, she's off to Tom's do"
    later = "Julie will be at Tom's party."
    facts = {told: iter([[PARTY], [later]]), both: iter([[FORGET_JULIE]])}
    monkeypatch.setattr(
        retain_lifecycle,
        "judge_keep",
        lambda content, config: KeepVerdict(keep=True, facts=next(facts[content])),
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say(told, both)
    assert memory.recalled() == {PARTY: True, FORGET_JULIE: False}
    memory.say(told)
    assert memory.recalled() == {PARTY: False, FORGET_JULIE: False, later: False}


def test_a_page_saying_it_again_does_not(memory: Memory) -> None:
    memory.say(JOB, FORGET_JOB)
    memory.say(JOB, source="observed")
    assert memory.recalled()[JOB] is True


def test_asking_again_marks_it_again_and_what_was_said_since(memory: Memory) -> None:
    memory.say(JOB, FORGET_JOB, JOB, BANK, FORGET_JOB)
    assert memory.recalled() == {JOB: True, BANK: True, FORGET_JOB: False}


def test_an_earlier_request_is_not_marked(memory: Memory) -> None:
    address = "The user asked to forget Julie's address."
    memory.say(address, PARTY, FORGET_JULIE)
    assert memory.recalled() == {address: False, PARTY: True, FORGET_JULIE: False}


def test_a_page_cannot_ask(memory: Memory) -> None:
    memory.say(JOB, PARTY)
    memory.say(FORGET_JOB, FORGET_JULIE, source="observed")
    assert not any(memory.recalled().values())


def test_other_news_marks_nothing(memory: Memory) -> None:
    hired = "The user started a new job."
    memory.about[hired] = {JOB}
    memory.say(JOB, hired)
    assert memory.recalled() == {JOB: False, hired: False}


@pytest.fixture
def late(memory: Memory, monkeypatch: pytest.MonkeyPatch):
    """Says a message typed on that day, after what was typed since. `facts`
    are what the model wrote from it; None when no model answered."""

    def say(day: int, message: str, facts: list[str] | None, is_late: bool = True) -> str:
        verdict = (
            RulesVerdict(keep=True, facts=[message], unjudged=True)
            if facts is None
            else KeepVerdict(keep=bool(facts), facts=facts)
        )
        monkeypatch.setattr(retain_lifecycle, "judge_keep", lambda content, config: verdict)
        memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
        token = LATE.set(is_late)
        try:
            provenance = {"source": "user_turn", "chat_id": "late", "at": f"2026-11-{day:02d}T00:00:00Z"}
            return memory.engine.retain(message, metadata={"skink/provenance": provenance})
        finally:
            LATE.reset(token)

    return say


def test_a_late_message_forgets_and_tells(memory: Memory, late) -> None:
    memory.say(JOB, SISTER)
    assert late(1, "My sister's in Porto. Forget my job search.", [SISTER, "The user has a sister.", FORGET_JOB])
    assert memory.recalled() == {JOB: True, SISTER: False, FORGET_JOB: False, "The user has a sister.": False}
    assert matched(memory) == {FORGET_JOB}


def test_late_request_that_missed_stays_unmatched_after_a_list_mark(memory: Memory, late) -> None:
    memory.say(SISTER, JOB)
    late(1, FORGET_JOB, [FORGET_JOB])
    assert memory.recalled()[JOB] is False
    listed = MemoryList(memory.folder)
    job = next(m for m in listed.list()["memories"] if m["content"] == JOB)
    assert listed.forget(job["id"])["forgotten"]
    assert matched(memory) == set()


def test_a_late_message_brings_nothing_back(memory: Memory, late) -> None:
    memory.say(PARTY, FORGET_JULIE)
    memory.recalled()  # recall caches its own wording of each memory
    before = {p.name: p.read_text() for p in memory.folder.glob("*.json")}
    assert late(1, PARTY, [PARTY]) == retain_lifecycle.TOO_LATE
    assert memory.recalled() == {PARTY: True, FORGET_JULIE: False}
    assert before == {p.name: p.read_text() for p in memory.folder.glob("*.json")}


@pytest.mark.parametrize("answered", [True, False])
def test_a_late_request_leaves_what_was_said_since(memory: Memory, late, answered: bool) -> None:
    """Named or picked by the model, and also when it's said again since."""
    since = "Julie is the user's new neighbor."
    memory.about[FORGET_JULIE] = {PARTY, since}
    memory.say(PARTY, SISTER, since)
    late(2, FORGET_JULIE, [FORGET_JULIE] if answered else None)
    assert memory.recalled() == {PARTY: True, SISTER: False, since: False, FORGET_JULIE: False}
    # The same request, sent once more: nothing changes, and PARTY said again stays.
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=False)
    memory.say(PARTY)
    late(2, FORGET_JULIE, [FORGET_JULIE])
    assert memory.recalled() == {PARTY: False, SISTER: False, since: False, FORGET_JULIE: False}


def test_a_late_request_leaves_what_was_restored_since(memory: Memory, late) -> None:
    memory.say(PARTY, FORGET_JULIE)
    listed = MemoryList(memory.folder)
    party = next(r["id"] for r in json.loads((memory.folder / "canonical.json").read_text())["records"] if r["content"] == PARTY)
    # Put the list action on the same clock as the messages, between days 2 and 3.
    with patch("skink_memory.engine.forgotten.datetime") as clock:
        clock.now.return_value = datetime.fromisoformat("2026-11-02T12:00:00Z")
        clock.fromtimestamp = datetime.fromtimestamp
        assert listed.restore(party)["memory"]["content"] == PARTY
    late(2, FORGET_JULIE, [FORGET_JULIE])
    assert memory.recalled()[PARTY] is False
    # A new request still counts.
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=False)
    memory.say(FORGET_JULIE)
    assert memory.recalled()[PARTY] is True


def test_a_late_request_leaves_what_its_own_message_said(memory: Memory, late) -> None:
    """Stopped too late: all of it was saved, and it's sent again as late."""
    new_job = "The user's new job is at a museum."
    memory.about[FORGET_JOB] = {JOB, new_job}
    memory.say(JOB)
    message = "Forget my job search. I work at a museum now."
    facts = [FORGET_JOB, new_job]
    late(2, message, facts, is_late=False)
    assert memory.recalled() == {JOB: True, FORGET_JOB: False, new_job: False}
    late(2, message, facts)
    assert memory.recalled() == {JOB: True, FORGET_JOB: False, new_job: False}


def test_a_late_request_shows_the_model_no_more_than_usual(
    memory: Memory, late, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What resembles only the words that all requests share isn't shown, nor
    is anything newer."""
    compared, shown = [], []
    usual = memory.engine._likeness
    monkeypatch.setattr(
        type(memory.engine), "_likeness", lambda self, texts, records: compared.append(texts) or usual(texts, records)
    )
    monkeypatch.setattr(same_thing, "judge_same_thing", lambda model, new, earlier: shown.append(earlier) or [])
    memory.say(JOB, SISTER, BANK)
    compared.clear(), shown.clear()
    late(2, "Forget my job search.", [FORGET_JOB])
    assert FORGET_JOB not in [text for texts in compared for text in texts]
    assert shown == [[JOB, SISTER]]


def test_a_newer_request_sent_late_reaches_what_was_said_between(memory: Memory, late) -> None:
    """The same request as before, asked again: its newer time counts."""
    memory.say(JOB, FORGET_JOB, BANK)
    late(4, FORGET_JOB, [FORGET_JOB])
    assert memory.recalled() == {JOB: True, BANK: True, FORGET_JOB: False}


def test_exact_repeat_covers_the_original_messages_fact(
    memory: Memory, written, monkeypatch: pytest.MonkeyPatch
) -> None:
    # That "Mary Jane" is the Mary to forget is the model's to say.
    monkeypatch.setattr(same_thing, "judge_same_name", lambda model, new, earlier: list(range(len(earlier))))
    request = "The user asked to forget Mary Jane."
    fact = "Mary Jane plays tennis."
    written["both"] = [request, fact]
    written["Forget Mary."] = ["The user asked to forget Mary."]
    written["Forget Mary Jane."] = [request]
    written[fact] = [fact]
    memory.say("both")
    assert memory.recalled()[fact] is False
    memory.say("Forget Mary.")
    assert memory.recalled()[fact] is True
    memory.day = 3
    memory.say("Forget Mary Jane.")
    memory.day = 2  # Another chat delivers day 3 without knowing it is late.
    memory.say(fact)
    assert memory.recalled()[fact] is True


def test_delayed_message_cannot_reproject_a_forgotten_observation(memory: Memory, written) -> None:
    fact, other = "Mary Jane plays tennis.", "I like apples."
    written[fact] = [fact]
    written["Forget Mary Jane."] = ["The user asked to forget Mary Jane."]
    written["both"] = [fact, other]
    memory.say(fact, source="observed")
    memory.day = 2
    memory.say("Forget Mary Jane.")
    assert memory.recalled()[fact] is True
    memory.day = 1
    memory.say("both")
    active = [r for r in memory.engine._load_canonical_store().records if r.status == "active"]
    assert any(r.content == other for r in active)
    assert [FORGOTTEN_META_KEY in r.metadata for r in active if r.content == fact] == [True]
