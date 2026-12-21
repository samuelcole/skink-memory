"""Overrides every model id a MilaMem config can carry.

Recall is always embedding-based (`RecallStrategyKind.SEMANTIC`), using only
the local `--embedding` model: keyword (BM25) recall can't link a query to a
memory that shares its meaning but none of its words. Cross-encoder
reranking stays off, so `cross_encoder_model` is never read and is left at
its (irrelevant) HEAMS default rather than pointed at a bi-encoder id it was
never built for.

`--llm client` points every model id at `CLIENT_MODEL`: the engine asks the
app's model over MCP sampling (`skink_memory.sampling`), and when none answers
it behaves as without one (retain stores the message as typed).

Every message the user typed is judged before it becomes a memory
(`engine/keep.py`): by the client's model with `--llm client`, and by local
rules when none answers or with `--llm none`.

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

from skink_memory.engine.design.delete.config import SelectionMode
from skink_memory.engine.keep import KeepJudgeConfig
from skink_memory.engine.milamem import MilaMemConfig
from skink_memory.engine.model_calls import CLIENT_MODEL
from skink_memory.engine.recall_strategies import RecallStrategyKind

NONE_LLM = "none"
CLIENT_LLM = "client"
LLM_CHOICES = (NONE_LLM, CLIENT_LLM)

# With the default embedder a fact and its correction ("lives in Leith", "lives
# in Glasgow") score about 0.67 to 0.77, under MilaMem's floor of 0.85.
CORRECTION_SIMILARITY_FLOOR = 0.6


def override_milamem_models(config: MilaMemConfig, *, llm: str, embedding: str) -> MilaMemConfig:
    if llm not in LLM_CHOICES:
        raise ValueError(f"unknown --llm {llm!r}; choose one of {LLM_CHOICES}")
    recall_strategy = config.recall_strategy.model_copy(
        update={"kind": RecallStrategyKind.SEMANTIC, "embed_model": embedding}
    )
    dedup_strategy = config.dedup_strategy.model_copy(update={"embed_model": embedding})

    llm_id = embedding if llm == NONE_LLM else CLIENT_MODEL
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
            "retain_judge_similarity_floor": (
                config.retain_judge_similarity_floor
                if llm == NONE_LLM
                else CORRECTION_SIMILARITY_FLOOR
            ),
            "recall_strategy": recall_strategy,
            "dedup_strategy": dedup_strategy,
            "consolidation": consolidation,
            "delete_strategy": delete_strategy,
            "keep_judge": KeepJudgeConfig(
                enabled=True, llm_model=None if llm == NONE_LLM else CLIENT_MODEL
            ),
        }
    )
