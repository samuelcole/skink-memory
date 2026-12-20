"""Registers skink-memory as a HEAMS memory system, for scoring it beside
stock MilaMem (SKK-9). Dev-only: imports the real `heams` package, which is
a `dev` dependency group member, never a packaged-runtime dependency.

skink-memory's own engine (`skink_memory.engine.milamem.MilaMemMemorySystem`)
already implements HEAMS's memory-system contract, but against skink-memory's
own copy of HEAMS's API classes (`skink_memory.engine.heams_api`, byte-identical
to `heams.memory_systems` apart from import paths -- see SKK-216). HEAMS's own
plugin loader checks `isinstance`/`issubclass` against its *real* classes, so
this module is the thin bridge: a config that really subclasses `heams`'s
`BaseMemoryConfig`, and a memory system that really subclasses `heams`'s
`BaseMemorySystem` and delegates every call to an inner `MilaMemMemorySystem`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from heams.memory_systems.api import (
    BaseConsolidationConfig,
    BaseMemoryConfig,
    BaseMemorySystem,
    MemoryPlugin,
    MemoryRuntimeContext,
    ModelUsage,
)
from pydantic import ConfigDict, Field

from skink_memory.engine.heams_api.api import MemoryEventTarget, MemoryOperationResult
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem


class SkinkMemoryConsolidationConfig(BaseConsolidationConfig):
    """`heams`'s consolidation switch, which its scenario runner reads as
    `config.consolidation.enabled`, keeping skink-memory's other consolidation
    settings (`llm_model`, prompts, ...) for the engine."""

    model_config = ConfigDict(extra="allow")


class SkinkMemoryConfig(BaseMemoryConfig):
    """Accepts the same `backend_config` shape as HEAMS's own `milamem.yaml`
    (recall_strategy, dedup_strategy, consolidation, delete_strategy, ...),
    just under `type: skink_memory`.

    Those fields aren't redeclared here: `heams`'s `BaseMemoryConfig` forbids
    extra fields, but this subclass allows them, so every field skink-memory's
    own `MilaMemConfig` understands passes through untouched to
    `to_engine_config`, which is the single place that actually validates
    them. Redeclaring the field list here would drift from `MilaMemConfig`
    whenever that config changes.

    `consolidation` is the one exception: `heams`'s `BaseMemoryConfig`
    already declares it, as a narrower type (`enabled: bool` only), so it is
    widened here to accept skink-memory's richer shape (`llm_model`,
    `cluster_system_prompt`, ...) while keeping the `enabled` attribute HEAMS
    reads.
    """

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    type: Literal["skink_memory"] = "skink_memory"
    consolidation: SkinkMemoryConsolidationConfig = Field(
        default_factory=SkinkMemoryConsolidationConfig
    )

    def with_runtime_storage(self, storage_dir: Path) -> "SkinkMemoryConfig":
        return self

    def to_engine_config(self) -> MilaMemConfig:
        """The same fields, validated as skink-memory's own engine config."""
        data = self.model_dump(exclude={"type"})
        data["type"] = "milamem"
        return MilaMemConfig.model_validate(data)


class SkinkMemorySystem(BaseMemorySystem):
    """Delegates every call to an inner `MilaMemMemorySystem`.

    The inner engine's `_retain_impl`/`_recall_impl`/`_delete_impl`/
    `_consolidate_impl` return `skink_memory.engine.heams_api.api
    .MemoryOperationResult`: a byte-identical copy of `heams`'s own class
    (SKK-216), so `heams`'s real `BaseMemorySystem` -- which only reads
    `.value`/`.status`/`.result`/`.payload`/`.error` off the result, never
    `isinstance`-checks it -- accepts it unchanged.
    """

    config: SkinkMemoryConfig

    def __init__(
        self,
        config: SkinkMemoryConfig,
        *,
        storage_dir: Path,
        event_sink: MemoryEventTarget | None = None,
        run_context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            config,
            storage_dir=storage_dir,
            event_sink=event_sink,
            run_context=run_context,
        )
        self._inner = MilaMemMemorySystem(
            config=config.to_engine_config(),
            storage_dir=storage_dir,
            event_sink=None,
            run_context=run_context,
        )

    def _retain_impl(
        self, content: str, metadata: dict[str, Any]
    ) -> MemoryOperationResult:
        return self._inner._retain_impl(content, metadata)

    def _recall_impl(self, query: str, top_k: int) -> MemoryOperationResult:
        return self._inner._recall_impl(query, top_k)

    def _delete_impl(self, query: str) -> MemoryOperationResult:
        return self._inner._delete_impl(query)

    def _consolidate_impl(
        self,
        context: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryOperationResult:
        return self._inner._consolidate_impl(context, metadata)

    def model_usage(self) -> list[ModelUsage] | None:
        """Re-validates the inner engine's usage records as `heams`'s real
        `ModelUsage`: `heams`'s own `MemoryOperationEvent` validates `usage`
        strictly against that exact pydantic model, so skink-memory's
        structurally-identical copy (SKK-216) isn't accepted as-is."""
        totals = self._inner.model_usage()
        if totals is None:
            return None
        return [ModelUsage.model_validate(total.model_dump()) for total in totals]

    def close(self) -> None:
        self._inner.close()


def _create(
    config: BaseMemoryConfig, runtime: MemoryRuntimeContext
) -> BaseMemorySystem:
    return SkinkMemorySystem(
        config=config,
        storage_dir=runtime.storage_dir,
        event_sink=runtime.event_sink,
        run_context=runtime.run_context,
    )


skink_memory_plugin = MemoryPlugin(
    type_name="skink_memory",
    display_name="skink-memory",
    config_model=SkinkMemoryConfig,
    create=_create,
)
