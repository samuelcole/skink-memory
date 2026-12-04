from __future__ import annotations

from datetime import datetime, timezone

from heams_memory_milamem.recall_strategies import RecallStrategyKind

from skink_memory.backends import DEFAULT_EMBEDDING, build_memory_system
from skink_memory.provenance import PROVENANCE_META_KEY


def test_llm_none_resolves_to_only_local_model_ids(tmp_path):
    memory = build_memory_system(
        "milamem", storage_dir=tmp_path, llm="none", embedding=DEFAULT_EMBEDDING
    )
    config = memory.config

    # Recall is embedding-based (never keyword-only), and never reranks, so
    # cross_encoder_model is never read regardless of its (HEAMS-default,
    # not-ours-to-fix) value: there is no code path that can load it.
    assert config.recall_strategy.kind is RecallStrategyKind.SEMANTIC
    assert config.recall_strategy.kind is not RecallStrategyKind.RERANK

    llm_bearing_model_ids = [
        config.recall_strategy.embed_model,
        config.dedup_strategy.embed_model,
        config.consolidation.llm_model,
        config.delete_strategy.planning.llm_model,
        config.delete_strategy.top_k_llm.llm_model,
    ]
    assert all(model_id.startswith("st:") for model_id in llm_bearing_model_ids)
    assert config.dedup_strategy.enabled is False
    assert config.consolidation.enabled is False


def test_llm_none_never_constructs_an_llm_client(tmp_path, monkeypatch):
    import heams_memory_milamem.model_calls as model_calls

    def _forbidden_completion(*args, **kwargs):
        raise AssertionError("an LLM client was constructed under --llm none")

    monkeypatch.setattr(model_calls, "completion", _forbidden_completion)

    memory = build_memory_system(
        "milamem", storage_dir=tmp_path, llm="none", embedding=DEFAULT_EMBEDDING
    )
    provenance = {
        "source": "user_turn",
        "chat_id": "chat-egress",
        "at": datetime.now(timezone.utc).isoformat(),
        "site": None,
        "fragment": None,
    }
    for _ in range(2):
        memory.retain(content="no model should run", metadata={PROVENANCE_META_KEY: provenance})
    memory.recall(query="no model", top_k=5)
    memory.delete("no model should run")
    result = memory.consolidate()
    assert result == "Canonical consolidation is disabled."
