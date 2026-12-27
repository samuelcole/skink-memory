"""A request to forget and the memory it names never replace each other, and a
forgotten memory said again is an ordinary one (SKK-566).

Replaced, a memory is gone from recall and from the person's list, with no way
back. Everyone here is made up, and the models are scripted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skink_memory.engine import consolidation, forgotten, recall_strategies, same_thing
from skink_memory.engine.consolidation import AnchorVerdict, ConsolidationVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem

DOG = "The user has a dog called Rex."
FORGET_DOG = "The user asked to forget their dog."
SISTER = "The user's sister is Tilda."
SISTER_AGAIN = "Tilda is the user's sister."


class Memory:
    def __init__(self, folder: Path) -> None:
        self.day = 0
        self.unrelated = False  # what the model says of any two memories
        self.compared: list[set[str]] = []
        self.offered: list[list[str]] = []
        self.engine = MilaMemMemorySystem(
            config=MilaMemConfig(
                name="requests",
                raw_store_path=str(folder / "raw.json"),
                canonical_store_path=str(folder / "canonical.json"),
                recall_strategy={"kind": "semantic"},
                retain_judge_similarity_floor=0.6,
            ),
            storage_dir=folder,
        )

    def say(self, *contents: str, source: str = "user_turn") -> None:
        for content in contents:
            self.day += 1
            provenance = {"source": source, "at": f"2026-11-{self.day:02d}T00:00:00Z"}
            self.engine.retain(content, metadata={"skink/provenance": provenance})

    def forget(self, content: str) -> None:
        store = self.engine._load_canonical_store()
        marked = forgotten.mark(store, [r.id for r in store.records if r.content == content])
        assert marked
        # Put the list action between the fixture's two typed messages,
        # rather than on the day this test happens to run.
        for record in store.records:
            if record.id in marked:
                record.metadata[forgotten.FORGOTTEN_META_KEY]['at'] = f'2026-11-{self.day:02d}T12:00:00Z'
        self.engine._save_canonical_store(store)

    def recalled(self) -> dict[str, bool]:
        """Each memory recall gives, and whether it's marked as forgotten."""
        found = [json.loads(text) for text, _ in self.engine.recall_scored("anything?", 10)]
        return {m["content"]: forgotten.FORGOTTEN_META_KEY in m["metadata"] for m in found}


@pytest.fixture(params=[("conflict", 0), ("conflict", 1), ("duplicate", 0), ("duplicate", 1)], ids=str)
def memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Memory:
    """Everything is alike, and the model says one of any two replaces the other."""
    memory = Memory(tmp_path)
    relationship, stays = request.param

    def judge_cluster(_config, records):
        memory.compared.append({record.content for record in records})
        if memory.unrelated:
            return ConsolidationVerdict(relationship="unrelated")
        return ConsolidationVerdict(relationship=relationship, canonical_id=records[stays].id)

    def judge_anchor(_config, anchor, candidates):
        memory.compared.append({record.content for record in [anchor, *candidates]})
        verdicts = [{"id": record.id, "relationship": relationship} for record in candidates]
        return AnchorVerdict.model_validate({"verdicts": verdicts})

    monkeypatch.setattr(recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts])
    def judge_same_thing(_model, _new, earlier):
        memory.offered.append(earlier)
        return []

    monkeypatch.setattr(same_thing, "judge_same_thing", judge_same_thing)
    monkeypatch.setattr(consolidation, "judge_cluster", judge_cluster)
    monkeypatch.setattr(consolidation, "judge_anchor", judge_anchor)
    return memory


def test_a_request_leaves_the_memory_it_names(memory: Memory) -> None:
    memory.say(DOG, FORGET_DOG)
    assert memory.recalled().keys() == {DOG, FORGET_DOG}


def test_a_memory_leaves_an_earlier_request(memory: Memory) -> None:
    memory.say(FORGET_DOG, DOG)
    assert memory.recalled().keys() == {DOG, FORGET_DOG}


def test_consolidation_leaves_both(memory: Memory) -> None:
    memory.say(DOG, FORGET_DOG)
    memory.engine.consolidate()
    assert memory.recalled().keys() == {DOG, FORGET_DOG}


def test_the_next_closest_is_still_compared(memory: Memory) -> None:
    memory.say(DOG, FORGET_DOG)
    memory.compared.clear()
    rex = "Rex is the user's dog."
    memory.say(rex)
    assert memory.compared == [{DOG, rex}]


def test_a_forgotten_memory_said_again_in_the_same_words(memory: Memory) -> None:
    memory.say(SISTER)
    memory.forget(SISTER)
    memory.say(SISTER)
    assert memory.recalled() == {SISTER: False}


def test_a_forgotten_memory_said_again_in_other_words(memory: Memory) -> None:
    memory.say(SISTER)
    memory.forget(SISTER)
    memory.say(SISTER_AGAIN)
    assert memory.recalled() == {SISTER: True, SISTER_AGAIN: False}


def test_a_page_saying_it_again_clears_nothing(memory: Memory) -> None:
    memory.say(SISTER)
    memory.forget(SISTER)
    memory.say(SISTER, source="observed")
    assert memory.recalled()[SISTER] is True


def test_what_a_page_said_is_no_longer_forgotten_once_typed(memory: Memory) -> None:
    memory.say(SISTER, source="observed")
    memory.forget(SISTER)
    memory.say(SISTER)
    assert memory.recalled() == {SISTER: False}
    assert not any(forgotten.is_marked(r) for r in memory.engine._load_canonical_store().records)


def test_typed_again_without_a_model(memory: Memory) -> None:
    memory.engine.config.dedup_strategy.enabled = False
    memory.say(SISTER)
    memory.forget(SISTER)
    memory.say(SISTER)
    assert not any(forgotten.is_marked(r) for r in memory.engine._load_canonical_store().records)


def test_no_model_is_shown_a_forgotten_memory(memory: Memory) -> None:
    memory.unrelated = True
    memory.say(SISTER, DOG)
    memory.forget(SISTER)
    memory.compared.clear()
    memory.offered.clear()
    memory.say("The user has a cat.", FORGET_DOG)
    memory.engine.consolidate()
    assert memory.offered and memory.compared
    assert not any(SISTER in shown for shown in [*memory.compared, *memory.offered])


def test_many_forgotten_memories_hide_nothing(memory: Memory) -> None:
    old = [f"The user's tooth number {n} aches." for n in range(25)]
    memory.unrelated = True
    memory.say(*old, DOG)
    store = memory.engine._load_canonical_store()
    for record in store.records:
        if record.content in old:
            forgotten.mark(store, [record.id])
    memory.engine._save_canonical_store(store)
    memory.offered.clear()
    memory.say(FORGET_DOG)
    assert memory.offered == [[DOG]]
