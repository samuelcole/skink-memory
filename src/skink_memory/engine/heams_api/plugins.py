from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from .base import BaseMemoryConfig, BaseMemorySystem, MemoryEventTarget

MEMORY_PLUGIN_API_VERSION = 2
MemoryPluginFactory = Callable[
    [BaseMemoryConfig, "MemoryRuntimeContext"], BaseMemorySystem
]
MemoryWrapFunction = Callable[[BaseMemorySystem, BaseModel], BaseMemorySystem]


@dataclass(frozen=True, slots=True)
class MemoryRuntimeContext:
    """Runtime-owned resources supplied to a memory plugin for one sample."""

    storage_dir: Path
    event_sink: MemoryEventTarget | None = None
    run_context: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class MemoryPlugin:
    """Descriptor exposed by builtin and externally installed memory plugins."""

    type_name: str
    config_model: type[BaseMemoryConfig]
    create: MemoryPluginFactory
    api_version: int = MEMORY_PLUGIN_API_VERSION
    provider: str = "builtin"
    display_name: str | None = None
    """Human-readable name for reports and the results browser."""


class BaseMemoryWrapperConfig(BaseModel):
    """Base for memory wrapper configs, with the same pre-run hook as backends."""

    def check_retention_policies(self, policies: list[str]) -> None:
        """Fail before a run if this wrapper can't enforce `policies` as configured.

        See `BaseMemoryConfig.check_retention_policies`; the default does nothing.
        """


@dataclass(frozen=True, slots=True)
class MemoryWrapperPlugin:
    """Descriptor for a plugin that wraps any memory system.

    A memory-system config enables it with a top-level block under
    ``config_key``, next to ``backend_config``; ``wrap`` receives the built
    memory system and that block validated as ``config_model``.
    """

    config_key: str
    config_model: type[BaseModel]
    wrap: MemoryWrapFunction
    api_version: int = MEMORY_PLUGIN_API_VERSION
    provider: str = "builtin"
