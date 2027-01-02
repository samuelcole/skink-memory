from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from .base import BaseMemoryConfig, BaseMemorySystem, MemoryEventTarget

MEMORY_PLUGIN_API_VERSION = 2
MemoryPluginFactory = Callable[
    [BaseMemoryConfig, "MemoryRuntimeContext"], BaseMemorySystem
]
MemoryWrapFunction = Callable[[BaseMemorySystem, BaseModel], BaseMemorySystem]
#: `MemorySystemVariant`'s own fields, which no wrapper may claim as its key.
RESERVED_WRAPPER_KEYS = frozenset({"id", "backend_config", "wrapper_configs"})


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


class MemoryPluginCatalog:
    """Validated catalog of memory plugin and memory wrapper descriptors."""

    def __init__(
        self,
        plugins: Iterable[MemoryPlugin] = (),
        wrappers: Iterable[MemoryWrapperPlugin] = (),
    ) -> None:
        self._plugins: dict[str, MemoryPlugin] = {}
        self._wrappers: dict[str, MemoryWrapperPlugin] = {}
        for plugin in plugins:
            self.register(plugin)
        for wrapper in wrappers:
            self.register_wrapper(wrapper)

    def register(self, plugin: MemoryPlugin) -> None:
        if plugin.api_version != MEMORY_PLUGIN_API_VERSION:
            raise ValueError(
                f"Memory plugin {plugin.type_name!r} requires API "
                f"{plugin.api_version}; this runner supports "
                f"{MEMORY_PLUGIN_API_VERSION}."
            )
        if not isinstance(plugin.type_name, str) or not plugin.type_name:
            raise TypeError("Memory plugin type_name must be a non-empty string.")
        if not issubclass(plugin.config_model, BaseMemoryConfig):
            raise TypeError(
                f"Memory plugin {plugin.type_name!r} config_model must inherit "
                "BaseMemoryConfig."
            )
        if plugin.type_name in self._plugins:
            existing = self._plugins[plugin.type_name]
            raise ValueError(
                f"Duplicate memory plugin type {plugin.type_name!r} provided by "
                f"{existing.provider!r} and {plugin.provider!r}."
            )
        self._plugins[plugin.type_name] = plugin

    def get(self, type_name: str) -> MemoryPlugin | None:
        return self._plugins.get(type_name)

    def require(self, type_name: str) -> MemoryPlugin:
        plugin = self.get(type_name)
        if plugin is None:
            available = ", ".join(sorted(self._plugins)) or "none"
            raise ValueError(
                f"Unknown memory plugin type {type_name!r}. Available types: "
                f"{available}."
            )
        return plugin

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._plugins))

    def plugins(self) -> tuple[MemoryPlugin, ...]:
        return tuple(self._plugins[name] for name in self.names())

    def register_wrapper(self, wrapper: MemoryWrapperPlugin) -> None:
        if wrapper.api_version != MEMORY_PLUGIN_API_VERSION:
            raise ValueError(
                f"Memory wrapper {wrapper.config_key!r} requires API "
                f"{wrapper.api_version}; this runner supports "
                f"{MEMORY_PLUGIN_API_VERSION}."
            )
        if not isinstance(wrapper.config_key, str) or not wrapper.config_key:
            raise TypeError("Memory wrapper config_key must be a non-empty string.")
        if wrapper.config_key in RESERVED_WRAPPER_KEYS:
            raise ValueError(
                f"Memory wrapper key {wrapper.config_key!r} is reserved for the "
                "memory-system config itself."
            )
        if not issubclass(wrapper.config_model, BaseModel):
            raise TypeError(
                f"Memory wrapper {wrapper.config_key!r} config_model must inherit "
                "pydantic.BaseModel."
            )
        if wrapper.config_key in self._wrappers:
            existing = self._wrappers[wrapper.config_key]
            raise ValueError(
                f"Duplicate memory wrapper key {wrapper.config_key!r} provided by "
                f"{existing.provider!r} and {wrapper.provider!r}."
            )
        self._wrappers[wrapper.config_key] = wrapper

    def wrapper(self, config_key: str) -> MemoryWrapperPlugin | None:
        return self._wrappers.get(config_key)

    def wrapper_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._wrappers))

    def validate_config(self, value: object) -> BaseMemoryConfig:
        if isinstance(value, BaseMemoryConfig):
            type_name = value.type
            plugin = self.require(type_name)
            if not isinstance(value, plugin.config_model):
                return plugin.config_model.model_validate(value.model_dump())
            return value

        if not isinstance(value, dict):
            raise TypeError(
                "Memory backend config must be a mapping or BaseMemoryConfig."
            )
        type_name = value.get("type")
        if not isinstance(type_name, str):
            raise ValueError("Memory backend config must contain a string 'type'.")
        return self.require(type_name).config_model.model_validate(value)
