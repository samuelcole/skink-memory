"""Asking Skink to forget something marks what it's about (SKK-578).

Nothing is destroyed or hidden: recall still gives it, marked, and saying it
again clears the mark. Everyone here is made up, and the models are scripted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skink_memory.engine import consolidation, recall_strategies, same_thing
from skink_memory.engine.consolidation import ConsolidationVerdict
from skink_memory.engine.design.retain import lifecycle as retain_lifecycle
from skink_memory.engine.forgotten import FORGOTTEN_META_KEY
from skink_memory.engine.keep import KeepJudgeConfig, KeepVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem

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
