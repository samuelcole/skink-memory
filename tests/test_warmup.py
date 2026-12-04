"""Red/green coverage for build_memory_system's embedder warm-up
(backends.py): the server's own startup must load the embedding model
before it can answer anything, not on the first turn — CONTRACT.md's 2.5s
turn-recall limit is far too short to pay for that load cold (measured:
~9.3s cold, ~0.1s once loaded)."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import heams_memory_milamem.recall_strategies as recall_strategies

from skink_memory.backends import DEFAULT_EMBEDDING, build_memory_system
from skink_memory.provenance import PROVENANCE_META_KEY

# Leaves comfortable headroom under CONTRACT.md's 2.5s turn-recall timeout
# while still catching a regression back to a cold first recall.
WARM_RECALL_LIMIT_S = 1.5


def _provenance() -> dict:
    return {
        "source": "user_turn",
        "chat_id": "chat-warmup",
        "at": datetime.now(timezone.utc).isoformat(),
        "site": None,
        "fragment": None,
    }


def test_build_memory_system_does_not_create_or_retain_any_memory(tmp_path):
    memory = build_memory_system(
        "milamem", storage_dir=tmp_path, llm="none", embedding=DEFAULT_EMBEDDING
    )

    assert not (tmp_path / "raw.json").exists()
    assert not (tmp_path / "canonical.json").exists()
    assert memory.recall(query="anything", top_k=5) == []


def test_build_memory_system_warms_the_embedder_before_first_use(tmp_path, monkeypatch):
    # A throwaway recall on an empty store would look like it warmed the
    # model without actually loading it (RecallLifecycle.run short-circuits
    # before embedding when there are no entries); check the model cache
    # directly instead, from a state that's genuinely cold regardless of
    # what an earlier test in this run already loaded.
    monkeypatch.setattr(recall_strategies, "_st_models", {})

    build_memory_system("milamem", storage_dir=tmp_path, llm="none", embedding=DEFAULT_EMBEDDING)

    model_key = DEFAULT_EMBEDDING.removeprefix("st:")
    assert model_key in recall_strategies._st_models


def test_first_real_recall_is_fast_once_the_server_has_started(tmp_path, monkeypatch):
    # Same cold-cache reset as above, so this result depends only on
    # backends.py's own warm-up, not on test execution order.
    monkeypatch.setattr(recall_strategies, "_st_models", {})

    memory = build_memory_system(
        "milamem", storage_dir=tmp_path, llm="none", embedding=DEFAULT_EMBEDDING
    )
    memory.retain(
        content="a fact to recall later", metadata={PROVENANCE_META_KEY: _provenance()}
    )

    start = time.monotonic()
    results = memory.recall(query="a fact to recall", top_k=1)
    elapsed = time.monotonic() - start

    assert results
    assert elapsed < WARM_RECALL_LIMIT_S, (
        f"first real recall took {elapsed:.2f}s; the embedder wasn't warmed by startup"
    )
