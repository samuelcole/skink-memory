"""SKK-532: a request to forget someone is linked to every earlier memory that
names them, whatever the similarity or the model says, so it leads them all.

Everyone here is made up.
"""

import json
import unicodedata
from pathlib import Path

import pytest

from skink_memory.engine import consolidation, recall_strategies, same_thing
from skink_memory.engine.consolidation import ConsolidationVerdict
from skink_memory.engine.design.retain import lifecycle as retain_lifecycle
from skink_memory.engine.keep import KeepJudgeConfig, KeepVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem


class Memory:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.news: dict[str, set[str]] = {}
        self.asked: list[tuple[str, list[str]]] = []
        self.engine = MilaMemMemorySystem(
            config=MilaMemConfig(
                name="names",
                raw_store_path=str(folder / "raw.json"),
                canonical_store_path=str(folder / "canonical.json"),
                recall_strategy={"kind": "semantic"},
                retain_judge_similarity_floor=0.6,
            ),
            storage_dir=folder,
        )

    def judge(self, llm_model: str, new: str, earlier: list[str]) -> list[int]:
        self.asked.append((new, earlier))
        return [i for i, content in enumerate(earlier) if content in self.news.get(new, ())]

    def say(self, *contents: str, source: str = "user_turn") -> None:
        for content in contents:
            day = len(self.records()) + 1
            provenance = {"source": source, "at": f"2026-11-{day:02d}T00:00:00Z"}
            self.engine.retain(content, metadata={"skink/provenance": provenance})

    def records(self) -> list[dict]:
        path = self.folder / "canonical.json"
        return json.loads(path.read_text())["records"] if path.exists() else []

    def linked(self, content: str) -> list[str]:
        """What the memory `content` is kept as news about, oldest first."""
        kept = next(r for r in self.records() if r["content"] == content)
        about = kept["metadata"].get(same_thing.NEWS_ABOUT_META_KEY, [])
        return [r["content"] for r in self.records() if r["id"] in about]

    def recall(self, query: str) -> list[str]:
        """As the app does: ten memories, dropping any under 0.25."""
        found = self.engine.recall_scored(query, 10)
        return [json.loads(text)["content"] for text, score in found if score >= 0.25]


@pytest.fixture
def memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Memory:
    memory = Memory(tmp_path)
    seen: list[str] = []

    def embed(model: str, texts: list[str]) -> list[list[float]]:
        # No two memories are alike, so no link comes from similarity. A
        # question is like each memory that holds its last word.
        vectors = []
        for text in texts:
            if text.endswith("?"):
                word = text.rstrip("?").split()[-1]
                vector = [float(word in other) for other in seen]
            else:
                if text not in seen:
                    seen.append(text)
                vector = [float(other == text) for other in seen]
            vectors.append(vector + [0.0] * (64 - len(vector)))
        return vectors

    monkeypatch.setattr(recall_strategies, "embed_texts", embed)
    monkeypatch.setattr(same_thing, "judge_same_thing", memory.judge)
    # "Sam Reed" may be the Sam to forget, which only a model can tell. This one
    # says so of every longer name.
    monkeypatch.setattr(
        same_thing, "judge_same_name", lambda model, new, earlier: list(range(len(earlier)))
    )
    monkeypatch.setattr(
        consolidation,
        "judge_cluster",
        lambda config, records: ConsolidationVerdict(
            relationship="related", canonical_id=records[0].id
        ),
    )
    return memory


def test_forget_leads_a_memory_that_only_the_name_ties_it_to(memory: Memory) -> None:
    pottery = "Tilda is teaching a pottery class on Thursday."
    memory.say("The user has a neighbor named Tilda.", pottery, "The user asked to forget Tilda.")
    assert memory.asked == []
    assert memory.recall("Who teaches pottery?") == ["The user asked to forget Tilda.", pottery]
    # Nothing is hidden or replaced.
    assert [r["status"] for r in memory.records()] == ["active"] * 3


@pytest.mark.parametrize(
    ("name", "named", "others"),
    [
        # Inside another word, or part of another name.
        (
            "Ann",
            ["Ann has a boat.", "The user met (Ann)."],
            ["The Annual meeting is in May.", "Mary-Ann has a boat.", "Joann has a boat."],
        ),
        ("Mary Lou", ["Mary Lou plays chess."], ["Mary plays chess.", "Lou plays chess."]),
        (
            "Zoë",
            ["Zoë’s birthday is in June.", "Zoë's cat is old."],
            ["Zo is a vet.", "Zoëlle is a vet."],
        ),
        # Two people with one first name.
        ("Sam Reed", ["Sam Reed is a plumber."], ["Sam Ortiz is a baker.", "Sam is a singer."]),
        ("Sam", ["Sam Reed is a plumber.", "Sam Ortiz is a baker."], ["Samuel is a singer."]),
        # A name that's an ordinary word.
        ("Rose", ["Rose lives in Leith."], ["The user rose early.", "The user grows roses."]),
        ("Will", ["The user is seeing Will on Friday."], ["The user will move in May."]),
        # Not a pattern.
        ("J.R.", ["The user works with J.R. on Mondays."], ["JARS are in the shed."]),
    ],
)
def test_only_memories_that_name_them_are_linked(
    memory: Memory, name: str, named: list[str], others: list[str]
) -> None:
    forget = f"The user asked to forget {name}" + ("" if name.endswith(".") else ".")
    memory.say(*others, *named, forget)
    assert memory.linked(forget) == named


def test_an_accent_matches_however_it_is_typed(memory: Memory) -> None:
    earlier = unicodedata.normalize("NFD", "Zoë has a boat.")
    forget = unicodedata.normalize("NFC", "The user asked to forget Zoë")
    memory.say(earlier, forget)
    assert memory.linked(forget) == [earlier]


@pytest.mark.parametrize("what", ["it", "that", "their old job", "everything"])
def test_what_is_not_a_name_is_left_to_the_model(memory: Memory, what: str) -> None:
    forget = f"The user asked to forget {what}."
    memory.say("The user said that it rained on their old job and everything.", forget)
    assert memory.linked(forget) == []


def test_other_news_that_names_someone_is_left_to_the_model(memory: Memory) -> None:
    moved, boat = "Tilda has moved to Leith.", "The user asked Tilda to forget the boat."
    memory.say("Tilda has a boat.", moved, boat)
    assert memory.linked(moved) == memory.linked(boat) == []


def test_names_are_linked_beside_what_the_model_picks(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(same_thing, "ASK_FLOOR", -1.0)
    monkeypatch.setattr(same_thing, "TYPED_FLOOR", -1.0)
    forget, boat = "The user asked to forget Tilda.", "The user's neighbor has a boat."
    memory.news = {forget: {boat}}
    memory.say(boat, "Tilda is a potter.", "Karl is a vet.", forget)
    assert memory.asked[-1] == (forget, [boat, "Tilda is a potter.", "Karl is a vet."])
    assert memory.linked(forget) == [boat, "Tilda is a potter."]


def test_names_are_linked_when_the_model_does_not_answer(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_model(*_: object) -> list[int]:
        raise RuntimeError("no client model")

    monkeypatch.setattr(same_thing, "ASK_FLOOR", -1.0)
    monkeypatch.setattr(same_thing, "TYPED_FLOOR", -1.0)
    monkeypatch.setattr(same_thing, "judge_same_thing", no_model)
    forget = "The user asked to forget Tilda."
    memory.say("Tilda is a potter.", "Karl is a vet.", forget)
    assert memory.linked(forget) == ["Tilda is a potter."]


def test_only_a_request_the_user_typed_is_linked(memory: Memory) -> None:
    forget = "The user asked to forget Tilda."
    memory.say("Tilda is a potter.")
    memory.say(forget, source="observed")
    assert memory.linked(forget) == []


def test_news_after_a_request_to_forget_still_leads_it(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(same_thing, "ASK_FLOOR", -1.0)
    monkeypatch.setattr(same_thing, "TYPED_FLOOR", -1.0)
    forget, back = "The user asked to forget Tilda.", "The user made up with Tilda."
    memory.news = {back: {forget}}
    memory.say("Tilda is a potter.", forget, back)
    assert memory.recall("Who is the potter?") == [back, "Tilda is a potter."]


def test_asking_again_links_what_was_said_in_between(memory: Memory) -> None:
    forget = "The user asked to forget Tilda."
    memory.say(forget, "Tilda is a potter.", "Karl is a vet.")
    assert memory.recall("Who is the potter?") == ["Tilda is a potter."]
    provenance = {"source": "user_turn", "at": "2026-11-20T00:00:00Z"}
    memory.engine.retain(forget, metadata={"skink/provenance": provenance})
    assert len(memory.records()) == 3
    assert memory.linked(forget) == ["Tilda is a potter."]
    assert memory.recall("Who is the potter?") == [forget, "Tilda is a potter."]


def test_asking_again_keeps_the_links_there_were(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(same_thing, "ASK_FLOOR", -1.0)
    monkeypatch.setattr(same_thing, "TYPED_FLOOR", -1.0)
    forget, boat = "The user asked to forget Tilda.", "The user's neighbor has a boat."
    memory.news = {forget: {boat}}
    memory.say(boat, forget, "Tilda is a potter.", forget)
    assert memory.linked(forget) == [boat, "Tilda is a potter."]


def test_asking_again_shows_no_model_what_does_not_resemble_it(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(same_thing, "ASK_FLOOR", -1.0)
    forget = "The user asked to forget Tilda."
    memory.say(forget, "Karl is a vet.", forget)
    assert memory.asked == []


def test_a_fact_from_the_same_message_is_not_linked(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    potter, forget = "Tilda is a potter.", "The user asked to forget Tilda."
    monkeypatch.setattr(
        retain_lifecycle,
        "judge_keep",
        lambda content, config: KeepVerdict(
            keep=True, facts=[potter, forget] if content == "both" else [content]
        ),
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say("Tilda has a boat.", "both")
    assert memory.linked(forget) == ["Tilda has a boat."]
