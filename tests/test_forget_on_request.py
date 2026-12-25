"""Asking Skink to forget something marks what it's about (SKK-578).

Nothing is destroyed or hidden: recall still gives it, marked, and saying it
again clears the mark. Everyone here is made up, and the models are scripted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skink_memory.engine import consolidation, keep, recall_strategies, same_thing
from skink_memory.engine.consolidation import ConsolidationVerdict
from skink_memory.engine.design.retain import lifecycle as retain_lifecycle
from skink_memory.engine.forgotten import FORGOTTEN_META_KEY
from skink_memory.engine.keep import LATE, KeepJudgeConfig, KeepVerdict, RulesVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem
from skink_memory.memory_list import MemoryList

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


def test_the_model_repeating_what_to_forget_leaves_the_mark(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved again, it would count as said again."""
    monkeypatch.setattr(
        keep, "_verdict", lambda content, config: KeepVerdict(keep=True, facts=facts[content])
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    debt, asked = "The user is in debt.", "The user asked to forget that they're in debt."
    facts = {"I'm in debt.": [debt], "Forget that I'm in debt.": [debt, asked]}
    memory.about[asked] = {debt}
    memory.say(*facts)
    assert memory.recalled() == {debt: True, asked: False}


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


def test_a_late_message_only_forgets(memory: Memory, late) -> None:
    memory.say(JOB, SISTER)
    assert late(1, "My sister's in Porto. Forget my job search.", [SISTER, "The user has a sister.", FORGET_JOB])
    assert memory.recalled() == {JOB: True, SISTER: False, FORGET_JOB: False}
    stored = "".join(p.read_text() for p in memory.folder.glob("*.json"))
    assert "has a sister" not in stored and "My sister's in" not in stored


def test_a_late_message_brings_nothing_back(memory: Memory, late) -> None:
    memory.say(PARTY, FORGET_JULIE)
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
