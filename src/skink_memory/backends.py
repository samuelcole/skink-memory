"""Builds skink-memory's engine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from skink_memory.engine.heams_api.api import BaseMemorySystem
from skink_memory.private_files import open_storage

if TYPE_CHECKING:
    from skink_memory.engine.milamem import MilaMemConfig

DEFAULT_EMBEDDING = "st:all-MiniLM-L6-v2"
# "milamem" is the name the app and CLI have always passed; it now means
# skink-memory's own engine, derived from MilaMem.
BACKENDS = ("milamem",)


def ensure_local_model_cache_env(storage_dir: Path) -> None:
    """Points sentence-transformers' cache at `storage_dir` unless the caller
    already chose a cache directory (tests share one across runs)."""
    cache_dir = storage_dir / "models"
    open_storage(storage_dir)
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(cache_dir))


def engine_config(*, llm: str, embedding: str) -> MilaMemConfig:
    """The engine settings the server runs with. The HEAMS benchmark's
    shipped arm (SKK-424) runs these too, so it scores what users get."""
    from skink_memory.engine.milamem import MilaMemConfig
    from skink_memory.milamem_config import override_milamem_models

    return override_milamem_models(MilaMemConfig(), llm=llm, embedding=embedding)


def load_model(*, storage_dir: Path, llm: str, embedding: str) -> None:
    """The slow part of build_memory_system, which reads nothing from the store."""
    ensure_local_model_cache_env(storage_dir)
    _warm_embedder(engine_config(llm=llm, embedding=embedding).recall_strategy.embed_model)


def build_memory_system(
    backend: str, *, storage_dir: Path, llm: str, embedding: str
) -> BaseMemorySystem:
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose one of {BACKENDS}")
    load_model(storage_dir=storage_dir, llm=llm, embedding=embedding)

    from skink_memory.engine.milamem import MilaMemMemorySystem

    memory = MilaMemMemorySystem(config=engine_config(llm=llm, embedding=embedding), storage_dir=storage_dir)
    # As in _warm_embedder: a remote model would be called over the network.
    if embedding.startswith(_SENTENCE_TRANSFORMERS_PREFIX):
        memory.prepare_recall()
    return memory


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

    from skink_memory.engine.recall_strategies import embed_texts

    embed_texts(embed_model, ["warm up the embedding model"])
