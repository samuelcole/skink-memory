"""SKK-455: the newest thing the user said about a match leads it.

The vectors reproduce scores measured with the real embedder. Each test asks as
Skink's app does: ten memories, dropping any that score under 0.25.
"""

import json
import math
from pathlib import Path

import pytest

from skink_memory.engine import recall_strategies
from skink_memory.engine.consolidation import ConsolidationConfig
from skink_memory.engine.dedup_strategies import DedupStrategyKind
from skink_memory.engine.heams_api.api import MemoryEntry
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem
from skink_memory.engine.recall_strategies import EmbeddingCache, SemanticRecallStrategy

APP_FLOOR = 0.25


def _unit(x: float, y: float) -> list[float]:
    return [x, y, math.sqrt(1 - x * x - y * y)]


VECTORS = {
    "How am I feeling?": [1.0, 0.0, 0.0],
    "feeling sick": _unit(0.33, 0.9),
    "over their cold": _unit(0.12, 0.7),
    "sick again": _unit(0.10, 0.8),
    "lives in Glasgow": _unit(0.05, -0.9),
}


@pytest.fixture(autouse=True)
def _vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [VECTORS[text] for text in texts]
    )


def _said(content: str, day: int, source: str = "user_turn") -> MemoryEntry:
    provenance = {"source": source, "at": f"2026-12-{day:02d}T00:00:00Z"}
    return MemoryEntry(content=content, metadata={"skink/provenance": provenance})


def _recall(*entries: MemoryEntry, top_k: int = 10) -> list[str]:
    strategy = SemanticRecallStrategy(
        embed_model="fake", embedding_cache=EmbeddingCache(), entry_key_fn=lambda e: e.content
    )
    ranked = strategy.rank(list(entries), "How am I feeling?", top_k)
    assert len(ranked) <= top_k
    return [entry.content for entry in ranked if entry.score >= APP_FLOOR]


def test_the_newer_statement_reaches_the_app_and_leads() -> None:
    assert _recall(_said("feeling sick", 1), _said("over their cold", 8)) == [
        "over their cold",
        "feeling sick",
    ]


def test_only_the_newest_of_several_leads() -> None:
    assert _recall(
        _said("sick again", 9), _said("feeling sick", 1), _said("over their cold", 8)
    ) == ["sick again", "feeling sick"]


def test_it_leads_even_when_one_memory_is_asked_for() -> None:
    entries = _said("feeling sick", 1), _said("over their cold", 8)
    assert _recall(*entries, top_k=1) == ["over their cold"]


def test_an_older_statement_does_not_lead() -> None:
    assert _recall(_said("feeling sick", 8), _said("over their cold", 1)) == ["feeling sick"]


def test_a_newer_unrelated_memory_is_not_lifted() -> None:
    assert _recall(_said("feeling sick", 1), _said("lives in Glasgow", 9)) == ["feeling sick"]


@pytest.mark.parametrize("source", ["observed", "inferred", "conversation", "import"])
def test_only_what_the_user_typed_leads(source: str) -> None:
    assert _recall(_said("feeling sick", 1), _said("over their cold", 8, source)) == [
        "feeling sick"
    ]


def test_memories_without_provenance_rank_as_before() -> None:
    entries = [MemoryEntry(content=c, metadata={}) for c in ("over their cold", "feeling sick")]
    assert _recall(*entries) == ["feeling sick"]


def test_the_correction_judge_is_told_forgetting_leaves_older_facts_true() -> None:
    assert "Asking to forget" in ConsolidationConfig().cluster_system_prompt


@pytest.mark.parametrize(
    ("day", "source", "expected"),
    [(9, "user_turn", 9), (1, "user_turn", 5), (9, "observed", 5)],
)
def test_saying_it_again_makes_it_the_newest(
    tmp_path: Path, day: int, source: str, expected: int
) -> None:
    store = tmp_path / "canonical.json"
    config = MilaMemConfig(
        name="again", raw_store_path=str(tmp_path / "raw.json"), canonical_store_path=str(store)
    )
    config.dedup_strategy.kind = DedupStrategyKind.BM25
    memory = MilaMemMemorySystem(config=config, storage_dir=tmp_path)
    for said in (_said("I feel sick.", 5), _said("I feel sick.", day, source)):
        memory.retain(said.content, metadata=said.metadata)
    (record,) = json.loads(store.read_text())["records"]
    assert record["metadata"]["skink/provenance"]["at"] == f"2026-12-{expected:02d}T00:00:00Z"
