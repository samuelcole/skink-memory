"""Overrides every model id a MilaMem config can carry.

Recall is always embedding-based (`RecallStrategyKind.SEMANTIC`), using only
the local `--embedding` model: keyword (BM25) recall can't link a query to a
memory that shares its meaning but none of its words. Cross-encoder
reranking stays off, so `cross_encoder_model` is never read and is left at
its (irrelevant) HEAMS default rather than pointed at a bi-encoder id it was
never built for.

`--llm none` disables every feature that would otherwise call a model:
retain-time dedup/reconciliation and consolidation stop needing one, and
delete falls back to exact-text matching. Dedup is disabled outright rather
than switched to its embedding-only mode, because even embedding-only dedup
still tries a retain-time LLM reconciliation call once two entries are
similar enough (see `RetainLifecycle.run`); every remaining model-id field
is still pinned to the embedding id, so nothing in the resolved config can
name a remote model by accident.
"""

from __future__ import annotations

from heams_memory_milamem.design.delete.config import SelectionMode
from heams_memory_milamem.milamem import MilaMemConfig
from heams_memory_milamem.recall_strategies import RecallStrategyKind

NONE_LLM = "none"


def override_milamem_models(config: MilaMemConfig, *, llm: str, embedding: str) -> MilaMemConfig:
    recall_strategy = config.recall_strategy.model_copy(
        update={"kind": RecallStrategyKind.SEMANTIC, "embed_model": embedding}
    )
    dedup_strategy = config.dedup_strategy.model_copy(update={"embed_model": embedding})

    llm_id = embedding if llm == NONE_LLM else llm
    consolidation = config.consolidation.model_copy(
        update={"llm_model": llm_id, "enabled": llm != NONE_LLM}
    )
    delete_strategy = config.delete_strategy.model_copy(
        update={
            "planning": config.delete_strategy.planning.model_copy(update={"llm_model": llm_id}),
            "top_k_llm": config.delete_strategy.top_k_llm.model_copy(update={"llm_model": llm_id}),
            "selection_mode": (
                SelectionMode.EXACT if llm == NONE_LLM else config.delete_strategy.selection_mode
            ),
        }
    )

    if llm == NONE_LLM:
        dedup_strategy = dedup_strategy.model_copy(update={"enabled": False})

    return config.model_copy(
        update={
            "recall_strategy": recall_strategy,
            "dedup_strategy": dedup_strategy,
            "consolidation": consolidation,
            "delete_strategy": delete_strategy,
        }
    )
