"""SKK-9: skink-memory must be a real HEAMS memory plugin, not just shaped
like skink-memory's own copy of HEAMS's API (see `engine/heams_api/`,
SKK-216). Exercises `heams`'s actual loader-side checks and a full
retain/recall round trip through the adapter, entirely offline (`llm="none"`,
a local embedding model) so it needs no provider key."""

from __future__ import annotations

from pathlib import Path

import pytest

heams = pytest.importorskip("heams")
from heams.memory_systems.base import BaseMemoryConfig, BaseMemorySystem
from heams.memory_systems.plugins import MemoryPlugin, MemoryPluginCatalog, MemoryRuntimeContext

from skink_memory.benchmarks.heams_adapter import SkinkMemoryConfig, skink_memory_plugin

EMBEDDING = "st:all-MiniLM-L6-v2"


def test_plugin_is_a_real_heams_memory_plugin():
    assert isinstance(skink_memory_plugin, MemoryPlugin)
    assert issubclass(skink_memory_plugin.config_model, BaseMemoryConfig)


def test_plugin_registers_in_a_real_catalog():
    catalog = MemoryPluginCatalog([skink_memory_plugin])
    assert catalog.require("skink_memory") is skink_memory_plugin


def _config(**overrides) -> SkinkMemoryConfig:
    data = {
        "type": "skink_memory",
        "recall_strategy": {"kind": "semantic", "embed_model": EMBEDDING},
        "dedup_strategy": {"enabled": False},
        "consolidation": {"enabled": False},
    }
    data.update(overrides)
    return SkinkMemoryConfig.model_validate(data)


def test_config_round_trips_through_milamem_config():
    engine_config = _config().to_engine_config()
    assert engine_config.type == "milamem"
    assert engine_config.recall_strategy.embed_model == EMBEDDING


def test_created_system_is_a_real_heams_base_memory_system(tmp_path: Path):
    system = skink_memory_plugin.create(
        _config(), MemoryRuntimeContext(storage_dir=tmp_path)
    )
    try:
        assert isinstance(system, BaseMemorySystem)
    finally:
        system.close()


def test_retain_then_recall_round_trips_through_the_inner_engine(tmp_path: Path):
    system = skink_memory_plugin.create(
        _config(), MemoryRuntimeContext(storage_dir=tmp_path)
    )
    try:
        system.retain("The sky over Austin was orange at sunset.")
        results = system.recall("Austin sunset", top_k=3)
        assert any("Austin" in result for result in results)
    finally:
        system.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_heams_scenario_runner_reads_the_consolidation_switch(tmp_path: Path, enabled: bool):
    """HEAMS's runner reads `config.consolidation.enabled` itself; skink-memory's
    richer consolidation settings must still reach the engine."""
    from heams.orchestration.scenario_runtime import consolidate_if_enabled

    config = _config(consolidation={"enabled": enabled, "llm_model": "openai:gpt-5.6-luna"})
    assert config.to_engine_config().consolidation.llm_model == "openai:gpt-5.6-luna"
    system = skink_memory_plugin.create(config, MemoryRuntimeContext(storage_dir=tmp_path))
    calls = []
    system.consolidate = lambda *args, **kwargs: calls.append(args)
    try:
        consolidate_if_enabled(system)
    finally:
        system.close()
    assert len(calls) == (1 if enabled else 0)
