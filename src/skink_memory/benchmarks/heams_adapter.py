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

import os
from pathlib import Path
from typing import Any, Literal

from heams.memory_systems.api import (
    BaseConsolidationConfig,
    BaseMemoryConfig,
    BaseMemorySystem,
    MemoryEntry,
    MemoryPlugin,
    MemoryRuntimeContext,
    ModelUsage,
)
from pydantic import BaseModel, ConfigDict, Field

from skink_memory.engine.heams_api.api import MemoryEventTarget, MemoryOperationResult
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem
from skink_memory.engine.model_calls import CLIENT_MODEL, set_client_completer
from skink_memory.provenance import PROVENANCE_META_KEY

# Where the shipped arm's local embedding model is cached, once for every run.
MODEL_CACHE = Path.home() / ".cache" / "skink-memory" / "models"


class SkinkMemoryConsolidationConfig(BaseConsolidationConfig):
    """`heams`'s consolidation switch, which its scenario runner reads as
    `config.consolidation.enabled`, keeping skink-memory's other consolidation
    settings (`llm_model`, prompts, ...) for the engine."""

    model_config = ConfigDict(extra="allow")


class ShippedSettings(BaseModel):
    """SKK-424: run skink-memory as Skink ships it. The engine takes the
    server's own settings (`backends.engine_config`, `--llm client` and the
    default local embedding model), with `client_model` answering for the
    app's model, and stores only what the user typed, as Skink's app does."""

    model_config = ConfigDict(extra="forbid")

    client_model: str = Field(description="The model that answers for the app's model.")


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
    skink_shipped: ShippedSettings | None = None

    def with_runtime_storage(self, storage_dir: Path) -> SkinkMemoryConfig:
        return self

    def to_engine_config(self) -> MilaMemConfig:
        """The same fields, validated as skink-memory's own engine config; or,
        for the shipped arm, the server's settings."""
        if self.skink_shipped is not None:
            from skink_memory.backends import DEFAULT_EMBEDDING, engine_config

            # Compare values, not `model_fields_set`: HEAMS saves each run's
            # config with its defaults filled in and reloads it on resume.
            keep = {"type", "name", "skink_shipped"}
            mine = self.model_dump(exclude=keep)
            stock = type(self)(name=self.name, skink_shipped=self.skink_shipped).model_dump(
                exclude=keep
            )
            own = {key for key in mine.keys() | stock.keys() if mine.get(key) != stock.get(key)}
            if own:
                raise ValueError(f"skink_shipped runs the server's settings; drop {sorted(own)}")
            return engine_config(llm="client", embedding=DEFAULT_EMBEDDING)
        data = self.model_dump(exclude={"type", "skink_shipped"})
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
        self._shipped = config.skink_shipped
        self._priming = False
        if self._shipped is not None:
            os.environ.setdefault("HF_HOME", str(MODEL_CACHE))
            os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(MODEL_CACHE))
            set_client_completer(_answering_with(self._shipped.client_model))
        self._inner = MilaMemMemorySystem(
            config=config.to_engine_config(),
            storage_dir=storage_dir,
            event_sink=None,
            run_context=run_context,
        )

    def _retain_impl(
        self, content: str, metadata: dict[str, Any]
    ) -> MemoryOperationResult:
        if self._shipped is not None:
            role = metadata.get("role")
            if self._priming and role is not None and role != "user":
                # Skink's app saves only what the user typed, never a reply.
                return MemoryOperationResult(
                    value="Not stored: Skink keeps only what the user typed.",
                    status="dropped",
                    result={"reason": f"role {role}", "write_count": 0},
                )
            if role == "user" or not self._priming:
                # Skink's agent can only recall; every memory is the app saving
                # what the user typed, judged first. So a write made mid-task
                # (the agent's own save, or a benchmark's) is judged as one too.
                metadata = {**metadata, PROVENANCE_META_KEY: _typed_by_user(metadata)}
        return self._inner._retain_impl(content, metadata)

    def prime_memory_entries(self, entries: list[MemoryEntry]) -> None:
        self._priming = True
        try:
            super().prime_memory_entries(entries)
        finally:
            self._priming = False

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
        # The shipped arm's "client" calls are answered by the stand-in, whose
        # own calls carry the tokens; the outer row would count each twice.
        return [
            ModelUsage.model_validate(total.model_dump())
            for total in totals
            if not (self._shipped is not None and total.model == CLIENT_MODEL)
        ]

    def close(self) -> None:
        self._inner.close()


def _typed_by_user(metadata: dict[str, Any]) -> dict[str, Any]:
    """The provenance Skink's app sets on a message the user typed."""
    return {
        "source": "user_turn",
        "chat_id": str(metadata.get("scenario_id") or metadata.get("session_id") or "heams"),
        "at": str(metadata.get("timestamp") or ""),
        "site": None,
        "fragment": None,
    }


def _answering_with(model: str):
    """Answers for the app's model. The engine still goes through its client
    path, as with the app (schema in the prompt, no structured output); the
    call itself is counted under `model`, so HEAMS prices it."""
    from skink_memory.engine import model_calls

    def complete(system: str, messages: list[dict[str, str]]) -> str:
        # HEAMS runs the agent's memory tools on its own event loop, where
        # any_llm's sync API otherwise refuses to run.
        response = model_calls.completion(
            model=model,
            messages=[{"role": "system", "content": system}, *messages],
            allow_running_loop=True,
        )
        return response.choices[0].message.content

    return complete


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
