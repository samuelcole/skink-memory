"""Builds the HEAMS memory system behind either backend."""

from __future__ import annotations

import os
from pathlib import Path

from heams.memory_systems.api import BaseMemorySystem

DEFAULT_EMBEDDING = "st:all-MiniLM-L6-v2"
NONE_LLM = "none"
BACKENDS = ("milamem", "example")


def ensure_local_model_cache_env(storage_dir: Path) -> None:
    """Points sentence-transformers' cache at `storage_dir` unless the caller
    already chose a cache directory (tests share one across runs)."""
    cache_dir = storage_dir / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(cache_dir))


def build_memory_system(
    backend: str, *, storage_dir: Path, llm: str, embedding: str
) -> BaseMemorySystem:
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose one of {BACKENDS}")
    storage_dir.mkdir(parents=True, exist_ok=True)
    ensure_local_model_cache_env(storage_dir)

    if backend == "example":
        from heams_memory_example.plugin import ExampleMemoryConfig, ExampleMemorySystem

        return ExampleMemorySystem(config=ExampleMemoryConfig(), storage_dir=storage_dir)

    from skink_memory.milamem_config import override_milamem_models
    from heams_memory_milamem.milamem import MilaMemConfig, MilaMemMemorySystem

    config = override_milamem_models(MilaMemConfig(), llm=llm, embedding=embedding)
    _warm_embedder(config.recall_strategy.embed_model)
    return MilaMemMemorySystem(config=config, storage_dir=storage_dir)


_SENTENCE_TRANSFORMERS_PREFIX = "st:"


def _warm_embedder(embed_model: str) -> None:
    """Loads the embedding model into memory now, so the server's own first
    answer to `recall` doesn't pay for it against CONTRACT.md's turn-recall
    timeout (measured: ~9s cold vs ~0.1s once loaded). Touches nothing in
    `storage_dir`: it only computes a throwaway embedding, never retain()
    or recall(), so it can't create or change a stored memory.

    Only `st:` (in-process sentence-transformers) ids are warmed. Any other
    `embed_model` names a remote embedding API; calling it here would make a
    network call this warm-up isn't meant to make, so it's left for the
    first real recall to pay for instead.
    """
    if not embed_model.startswith(_SENTENCE_TRANSFORMERS_PREFIX):
        return

    from heams_memory_milamem.recall_strategies import embed_texts

    embed_texts(embed_model, ["warm up the embedding model"])
