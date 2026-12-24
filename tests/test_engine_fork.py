"""skink-memory runs its own engine, derived from HEAMS's MilaMem, and keeps
every store stock MilaMem wrote, and the other way round.

Stock MilaMem (`heams-memory-milamem`, at the commit `pyproject.toml` pins)
is a development dependency only, kept for these comparisons.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import HF_CACHE_DIR, mcp_client

EMBEDDING = "st:all-MiniLM-L6-v2"

RECORDS = [
    ("I want a quiet cabin by a lake, somewhere off the grid.", "user_turn", None),
    ("My dad would love giraffe-themed things for Christmas.", "user_turn", None),
    ("Katie wears a size large, maybe extra large, in robes.", "user_turn", None),
    (
        "Date: 2026-12-10\nSites: https://tale.fyi\n- the agent opened on tale.fyi/walden",
        "observed",
        "https://tale.fyi",
    ),
    (
        "Skink's guess from your browsing: You prefer fast-paced mysteries to slow classics.",
        "inferred",
        "https://tale.fyi",
    ),
    ("lol", "user_turn", None),
]
DELETED = "lol"
QUERIES = [
    "what should I read tonight",
    "gift ideas for my family",
    "where would I like to live",
]


def _provenance(index: int, source: str, site: str | None) -> dict:
    return {
        "source": source,
        "chat_id": f"chat-{index}",
        "at": f"2026-12-1{index % 3}T0{index}:00:00.000Z",
        "site": site,
        "fragment": None,
    }


def _stock_milamem(storage: Path):
    """Stock MilaMem configured as skink-memory configures its engine for
    `--llm none` (see `milamem_config.py`), built from stock's own classes."""
    from heams_memory_milamem.design.delete.config import SelectionMode
    from heams_memory_milamem.milamem import MilaMemConfig, MilaMemMemorySystem
    from heams_memory_milamem.recall_strategies import RecallStrategyKind

    config = MilaMemConfig()
    config = config.model_copy(
        update={
            "recall_strategy": config.recall_strategy.model_copy(
                update={"kind": RecallStrategyKind.SEMANTIC, "embed_model": EMBEDDING}
            ),
            "dedup_strategy": config.dedup_strategy.model_copy(
                update={"embed_model": EMBEDDING, "enabled": False}
            ),
            "consolidation": config.consolidation.model_copy(
                update={"llm_model": EMBEDDING, "enabled": False}
            ),
            "delete_strategy": config.delete_strategy.model_copy(
                update={
                    "planning": config.delete_strategy.planning.model_copy(
                        update={"llm_model": EMBEDDING}
                    ),
                    "top_k_llm": config.delete_strategy.top_k_llm.model_copy(
                        update={"llm_model": EMBEDDING}
                    ),
                    "selection_mode": SelectionMode.EXACT,
                }
            ),
        }
    )
    storage.mkdir(parents=True, exist_ok=True)
    return MilaMemMemorySystem(config=config, storage_dir=storage)


def _parsed(rendered: list[str], scores: list[float | None]) -> list[dict]:
    from skink_memory.server import _parse_rendered_entry

    parsed = [_parse_rendered_entry(entry) for entry in rendered]
    for entry, score in zip(parsed, scores, strict=True):
        if score is not None:
            entry["score"] = score
    return parsed


def _stock_recall(stock, query: str, top_k: int) -> list[dict]:
    """Stock MilaMem's `recall` returns strings only; its scores are in the
    result `_recall_impl` hands the logger."""
    result = stock._recall_impl(query, top_k)
    return _parsed(result.value, result.result.get("scores") or [None] * len(result.value))


def _without_scores(memories: list[dict]) -> list[dict]:
    return [{key: value for key, value in memory.items() if key != "score"} for memory in memories]


def _assert_same_recall(expected: list[dict], actual: list[dict]) -> None:
    assert _without_scores(actual) == _without_scores(expected)
    assert all("score" in memory for memory in expected)
    for want, got in zip(expected, actual):
        assert got["score"] == pytest.approx(want["score"], abs=1e-6)


def test_the_runtime_never_imports_heams(tmp_path):
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import skink_memory.server, skink_memory.omp_exchange, skink_memory.omp_runtime\n"
        "from skink_memory.backends import build_memory_system\n"
        f"build_memory_system('milamem', storage_dir=Path({str(tmp_path)!r}), llm='none', embedding={EMBEDDING!r})\n"
        "print(json.dumps(sorted(name for name in sys.modules if name == 'heams' or name.startswith(('heams.', 'heams_')))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={"HF_HOME": str(HF_CACHE_DIR), "SENTENCE_TRANSFORMERS_HOME": str(HF_CACHE_DIR)},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


def test_the_engine_is_skink_memorys_own():
    from skink_memory.backends import build_memory_system  # noqa: F401
    from skink_memory.engine.milamem import MilaMemMemorySystem

    assert MilaMemMemorySystem.__module__ == "skink_memory.engine.milamem"


@pytest.mark.semantic
async def test_a_store_stock_milamem_wrote_recalls_the_same_in_skink_memory(tmp_path):
    stock = _stock_milamem(tmp_path)
    for index, (content, source, site) in enumerate(RECORDS):
        stock.retain(content=content, metadata={"skink/provenance": _provenance(index, source, site)})
    stock.delete(DELETED)
    expected = {query: _stock_recall(stock, query, 10) for query in QUERIES}
    assert all(expected.values())
    assert all(memory["content"] != DELETED for memories in expected.values() for memory in memories)
    del stock

    async with mcp_client(backend="milamem", storage=tmp_path, embedding=EMBEDDING) as session:
        for query in QUERIES:
            recalled = await session.call_tool("recall", {"query": query, "top_k": 10})
            _assert_same_recall(expected[query], recalled.structuredContent["memories"])


@pytest.mark.semantic
async def test_a_store_skink_memory_wrote_recalls_the_same_in_stock_milamem(tmp_path):
    expected = {}
    async with mcp_client(backend="milamem", storage=tmp_path, embedding=EMBEDDING) as session:
        for index, (content, source, site) in enumerate(RECORDS):
            stored = await session.call_tool(
                "retain",
                {"content": content},
                meta={"skink/provenance": _provenance(index, source, site)},
            )
            assert stored.structuredContent["stored"] is True  # one of them is a question
        await session.call_tool("delete", {"query": DELETED})
        for query in QUERIES:
            recalled = await session.call_tool("recall", {"query": query, "top_k": 10})
            expected[query] = recalled.structuredContent["memories"]
    assert all(expected.values())

    stock = _stock_milamem(tmp_path)
    for query in QUERIES:
        _assert_same_recall(expected[query], _stock_recall(stock, query, 10))
