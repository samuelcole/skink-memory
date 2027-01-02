"""SKK-455: the newest thing the user said about a match leads it.

The vectors reproduce scores measured with the real embedder, and the scripted
model answers what each new memory is news about. Each test asks as Skink's
app does: ten memories, dropping any that score under 0.25.
"""

import json
import math
from pathlib import Path

import pytest

from skink_memory.engine.ai_history import showing
from skink_memory.engine import consolidation, model_calls, recall_strategies, same_thing
from skink_memory.engine.consolidation import ConsolidationConfig, ConsolidationVerdict
from skink_memory.engine.design.recall.lifecycle import _newest_lead, _same_thing_links
from skink_memory.engine.design.retain import lifecycle as retain_lifecycle
from skink_memory.engine.design.storage_type import CanonicalMemoryRecord
from skink_memory.engine.heams_api.api import MemoryEntry
from skink_memory.engine.keep import KeepJudgeConfig, KeepVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem

APP_FLOOR = 0.25
QUERY = "How am I feeling?"


def _unit(x: float, y: float) -> list[float]:
    return [x, y, math.sqrt(1 - x * x - y * y)]


VECTORS = {
    QUERY: [1.0, 0.0, 0.0],
    "feeling sick": _unit(0.33, 0.9),
    "over their cold": _unit(0.12, 0.7),
    "sick again": _unit(0.10, 0.8),
    # As much like "feeling sick" as "over their cold" is, but not about it.
    "reading a lot": _unit(0.12, 0.71),
    "lives in Glasgow": _unit(0.05, -0.9),
}
# What the scripted model says each memory is news about.
NEWS = {
    "over their cold": {"feeling sick", "sick again"},
    "sick again": {"feeling sick", "over their cold"},
    "feeling sick": {"over their cold"},
}


class Memory:
    def __init__(self, folder: Path, relationship: str = "related") -> None:
        self.folder = folder
        self.asked: list[tuple[str, list[str]]] = []
        self.news = NEWS
        self.relationship = relationship
        self.engine = MilaMemMemorySystem(
            config=MilaMemConfig(
                name="leads",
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

    def say(self, content: str, day: int, source: str = "user_turn") -> None:
        provenance = {"source": source, "at": f"2026-12-{day:02d}T00:00:00Z"}
        self.engine.retain(content, metadata={"skink/provenance": provenance})

    def recall(self, top_k: int = 10) -> list[str]:
        found = self.engine.recall_scored(QUERY, top_k)
        assert len(found) <= top_k
        assert not any("_canonical_record_id" in rendered for rendered, _ in found)
        return [json.loads(text)["content"] for text, score in found if score >= APP_FLOOR]

    def records(self) -> dict[str, dict]:
        return {
            r["content"]: r
            for r in json.loads((self.folder / "canonical.json").read_text())["records"]
        }


@pytest.fixture
def memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Memory:
    memory = Memory(tmp_path)
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [VECTORS[text] for text in texts]
    )
    monkeypatch.setattr(same_thing, "judge_same_thing", memory.judge)
    monkeypatch.setattr(
        consolidation,
        "judge_cluster",
        lambda config, records: ConsolidationVerdict(
            relationship=memory.relationship, canonical_id=records[0].id
        ),
    )
    return memory


def test_the_newer_statement_reaches_the_app_and_leads(memory: Memory) -> None:
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    assert memory.recall() == ["over their cold", "feeling sick"]


def test_similar_wording_about_something_else_does_not_lead(memory: Memory) -> None:
    memory.say("feeling sick", 1)
    memory.say("reading a lot", 8)
    assert memory.asked == [("reading a lot", ["feeling sick"])]
    assert memory.recall() == ["feeling sick"]


def test_only_the_newest_of_several_leads(memory: Memory) -> None:
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    memory.say("sick again", 9)
    assert memory.recall() == ["sick again", "feeling sick"]


def test_news_about_the_news_leads(memory: Memory) -> None:
    # "Back together" leads what "forget Julie" led, even where the model
    # linked it only to "forget Julie".
    memory.news = {"over their cold": {"feeling sick"}, "sick again": {"over their cold"}}
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    memory.say("sick again", 9)
    assert memory.recall() == ["sick again", "feeling sick"]


def test_a_replaced_memory_passes_its_links_on(memory: Memory) -> None:
    memory.news = {"over their cold": {"feeling sick"}}
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    memory.relationship = "conflict"
    memory.say("sick again", 9)
    assert memory.records()["over their cold"]["status"] == "superseded"
    assert memory.recall() == ["sick again", "feeling sick"]


def test_it_leads_even_when_one_memory_is_asked_for(memory: Memory) -> None:
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    assert memory.recall(top_k=1) == ["over their cold"]


def test_an_older_statement_saved_later_does_not_lead(memory: Memory) -> None:
    memory.say("feeling sick", 8)
    memory.say("over their cold", 1)
    assert memory.recall() == ["feeling sick"]


def test_a_dissimilar_memory_is_not_asked_about(memory: Memory) -> None:
    memory.say("feeling sick", 1)
    memory.say("lives in Glasgow", 9)
    assert memory.asked == []
    assert memory.recall() == ["feeling sick"]


def test_a_request_to_forget_leads_a_plan_that_names_the_person(memory: Memory) -> None:
    # "The user asked to forget Julie." and "Julie is going to Tom's party on
    # Saturday." are only 0.43 alike (SKK-532).
    VECTORS.update(
        {"Julie's going to the party": _unit(0.9, 0.0), "forget Julie": _unit(0.1, 0.618)}
    )
    memory.news = {"forget Julie": {"Julie's going to the party"}}
    memory.say("Julie's going to the party", 1)
    memory.say("forget Julie", 8)
    assert memory.recall() == ["forget Julie", "Julie's going to the party"]


@pytest.mark.parametrize("source", ["observed", "inferred", "conversation", "import"])
def test_only_what_the_user_typed_leads(memory: Memory, source: str) -> None:
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8, source)
    assert memory.asked == []
    assert memory.recall() == ["feeling sick"]


def test_without_a_model_memories_rank_by_their_own_scores(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_model(*_: object) -> list[int]:
        raise RuntimeError("no client model")

    monkeypatch.setattr(same_thing, "judge_same_thing", no_model)
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    assert set(memory.records()) == {"feeling sick", "over their cold"}
    assert memory.recall() == ["feeling sick"]


def test_a_model_that_just_failed_is_not_asked_again(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_model(*_: object) -> None:
        raise RuntimeError("no client model")

    monkeypatch.setattr(consolidation, "judge_cluster", no_model)
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    assert set(memory.records()) == {"feeling sick", "over their cold"}
    assert memory.asked == []


def test_without_a_model_none_is_asked_what_it_is_news_about(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_calls, "_client_completer", None)
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    assert set(memory.records()) == {"feeling sick", "over their cold"}
    assert memory.asked == []


def test_the_model_is_shown_more_than_the_duplicate_check_is(memory: Memory) -> None:
    julie = [f"Julie {n}" for n in range(24)]
    VECTORS.update({text: _unit(0.3, 0.9) for text in julie})
    for day, text in enumerate(julie, 1):
        memory.say(text, day)
    assert len(memory.asked[-1][1]) == same_thing.ASK_AT_MOST


def test_the_model_sees_earlier_memories_in_the_order_they_were_said(memory: Memory) -> None:
    memory.say("sick again", 1)
    memory.say("feeling sick", 2)
    memory.say("reading a lot", 3)
    memory.say("over their cold", 4)
    assert memory.asked[-1][1] == ["sick again", "feeling sick", "reading a lot"]


def test_facts_from_one_message_are_shown_in_the_order_it_states_them(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts = {"sick, and reading": ["feeling sick", "reading a lot"]}
    monkeypatch.setattr(
        retain_lifecycle,
        "judge_keep",
        lambda content, config: KeepVerdict(keep=True, facts=facts.get(content, [content])),
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say("sick, and reading", 1)
    memory.say("over their cold", 8)
    # By similarity to "over their cold", "reading a lot" would come first.
    assert memory.asked[-1] == ("over their cold", ["feeling sick", "reading a lot"])


def test_a_model_that_calls_its_reason_rules_is_still_asked(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        retain_lifecycle,
        "judge_keep",
        lambda content, config: KeepVerdict(keep=True, facts=[content], reason="rules"),
    )
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True)
    memory.say("feeling sick", 1)
    memory.say("over their cold", 8)
    assert memory.recall() == ["over their cold", "feeling sick"]


def test_of_two_said_at_the_same_time_the_later_one_leads() -> None:
    def record(record_id: str, sequence: int, day: int) -> CanonicalMemoryRecord:
        provenance = {"source": "user_turn", "at": f"2026-12-{day:02d}T00:00:00Z"}
        news = {} if record_id == "old" else {same_thing.NEWS_ABOUT_META_KEY: ["old"]}
        return CanonicalMemoryRecord.model_construct(
            id=record_id,
            content=record_id,
            metadata={"skink/provenance": provenance, **news},
            sequence=sequence,
            status="active",
        )

    records = [record("old", 1, 1), record("z first", 2, 8), record("a second", 3, 8)]
    old = MemoryEntry(content="old", metadata={"_canonical_record_id": "old"}, score=0.5)
    ranked = _newest_lead([old, old], records, _same_thing_links(records))
    assert ranked[0].content == "a second"


def test_an_answer_outside_the_list_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = {"new_is_about": "c", "something_else": [1], "still_true": [], "changed": [2, 0, 9, 2]}
    monkeypatch.setattr(
        model_calls, "_client_completer", lambda system, messages: json.dumps(answer)
    )
    with showing(()):
        assert same_thing.judge_same_thing(model_calls.CLIENT_MODEL, "c", ["a", "b"]) == [1]


def test_the_correction_judge_is_told_forgetting_leaves_older_facts_true() -> None:
    assert "Asking to forget" in ConsolidationConfig().cluster_system_prompt


@pytest.mark.parametrize(
    ("day", "source", "expected"),
    [(9, "user_turn", 9), (1, "user_turn", 5), (9, "observed", 5)],
)
def test_saying_it_again_makes_it_the_newest(
    memory: Memory, day: int, source: str, expected: int
) -> None:
    memory.say("feeling sick", 5)
    memory.say("feeling sick", day, source)
    provenance = memory.records()["feeling sick"]["metadata"]["skink/provenance"]
    assert provenance["at"] == f"2026-12-{expected:02d}T00:00:00Z"


def test_said_again_it_leads_what_was_news_about_it(memory: Memory) -> None:
    memory.news = {"feeling sick": {"over their cold"}}
    memory.say("over their cold", 1)
    memory.say("feeling sick", 8)
    assert memory.recall() == ["feeling sick"]
    memory.say("over their cold", 9)
    assert memory.recall() == ["over their cold", "feeling sick"]


def test_said_again_in_other_words_the_kept_memory_is_the_newest(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def keeps_the_older(config: object, records: list) -> ConsolidationVerdict:
        same = {records[0].content, records[1].content} == {"over their cold", "well again"}
        return ConsolidationVerdict(
            relationship="duplicate" if same else "related", canonical_id=records[1].id
        )

    monkeypatch.setattr(consolidation, "judge_cluster", keeps_the_older)
    monkeypatch.setitem(VECTORS, "well again", _unit(0.12, 0.69))
    memory.say("over their cold", 1)
    memory.say("feeling sick", 8)
    memory.say("well again", 9)
    assert memory.records()["well again"]["status"] == "superseded"
    assert memory.recall() == ["over their cold", "feeling sick"]
