"""SKK-9: skink-memory must be a real HEAMS memory plugin, not just shaped
like skink-memory's own copy of HEAMS's API (see `engine/heams_api/`,
SKK-216). Exercises `heams`'s actual loader-side checks and a full
retain/recall round trip through the adapter, entirely offline (`llm="none"`,
a local embedding model) so it needs no provider key."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

heams = pytest.importorskip("heams")
from heams.memory_systems.base import BaseMemoryConfig, BaseMemorySystem
from heams.memory_systems.plugins import (
    MemoryPlugin,
    MemoryPluginCatalog,
    MemoryRuntimeContext,
)
from heams.memory_systems.shared_types import MemoryEntry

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


# SKK-424: an arm that runs skink-memory as Skink ships it.

STAND_IN = "openai:gpt-5.6-luna"


def _shipped() -> SkinkMemoryConfig:
    return SkinkMemoryConfig.model_validate(
        {"type": "skink_memory", "name": "skink_memory_shipped", "skink_shipped": {"client_model": STAND_IN}}
    )


def test_shipped_arm_runs_the_servers_engine_config():
    """The server's own settings, not MilaMem's campaign: built by the same
    function the server uses, so the arm follows every change to them."""
    from skink_memory.backends import DEFAULT_EMBEDDING, engine_config

    served = engine_config(llm="client", embedding=DEFAULT_EMBEDDING)
    assert _shipped().to_engine_config().model_dump() == served.model_dump()
    assert served.keep_judge.enabled


def test_shipped_arm_refuses_engine_settings_of_its_own():
    with pytest.raises(ValueError, match="skink_shipped"):
        SkinkMemoryConfig.model_validate(
            {"type": "skink_memory", "skink_shipped": {"client_model": STAND_IN}, "top_k": 3}
        ).to_engine_config()


class _FakeModel:
    """Stands in for the provider: keeps any message that says the user is
    vegetarian, as that one fact; counts what it was asked."""

    def __init__(self):
        self.models = []

    def __call__(self, **kwargs):
        from types import SimpleNamespace

        from skink_memory.engine.keep import KEEP_SYSTEM_PROMPT

        self.models.append(kwargs["model"])
        system = kwargs["messages"][0]["content"]
        if KEEP_SYSTEM_PROMPT not in system:
            raise RuntimeError("only the keep-judge is faked")
        said = kwargs["messages"][-1]["content"]
        verdict = (
            {"keep": True, "facts": ["The user is vegetarian."], "reason": "diet"}
            if "vegetarian" in said
            else {"keep": False, "facts": [], "reason": "a question"}
        )
        message = SimpleNamespace(content=json.dumps(verdict))
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage, model=kwargs["model"])


def _content(hit: str) -> str:
    """A recalled memory's text: recall renders one with metadata as JSON."""
    return json.loads(hit)["content"] if hit.startswith("{") else hit


def test_shipped_arm_stores_what_the_user_typed_through_the_keep_judge(tmp_path: Path, monkeypatch):
    """Skink stores only what the user typed, judged first, and never the
    assistant's replies. Text with no role (two people talking) is stored as
    it is."""
    import any_llm

    fake = _FakeModel()
    monkeypatch.setattr(any_llm, "completion", fake)
    system = skink_memory_plugin.create(_shipped(), MemoryRuntimeContext(storage_dir=tmp_path))
    try:
        system.prime_memory_entries(
            [
                MemoryEntry(content="You could try a mushroom risotto in Lisbon tonight.", metadata={"role": "assistant"}),
                MemoryEntry(content="I'm vegetarian. What should I cook in Lisbon tonight?", metadata={"role": "user"}),
                MemoryEntry(content="What's the weather in Lisbon?", metadata={"role": "user"}),
                MemoryEntry(content="Caroline went hiking in Lisbon last weekend."),
            ]
        )
        recalled = " | ".join(_content(hit) for hit in system.recall("Lisbon", top_k=10))
        usage = {total.model: total for total in system.model_usage() or []}
    finally:
        system.close()
    assert "risotto" not in recalled
    assert "weather" not in recalled
    assert "The user is vegetarian." in recalled
    assert "What should I cook" not in recalled
    assert "Caroline went hiking" in recalled
    assert fake.models and set(fake.models) == {STAND_IN}
    assert usage[STAND_IN].input_tokens == 100 * len(fake.models)
    assert "client" not in usage


def test_shipped_arm_judges_what_is_saved_mid_task(tmp_path: Path, monkeypatch):
    """Skink's agent can only recall: every memory is the app saving what the
    user typed, judged first. So a write made mid-task (the agent's own save,
    or a benchmark's) goes through the keep-judge too, whatever role it has."""
    import any_llm

    fake = _FakeModel()
    monkeypatch.setattr(any_llm, "completion", fake)
    system = skink_memory_plugin.create(_shipped(), MemoryRuntimeContext(storage_dir=tmp_path))
    try:
        system.retain("The user is vegetarian, they said in Lisbon.")
        system.retain("What's the weather in Lisbon?", {"role": "assistant"})
        recalled = " | ".join(_content(hit) for hit in system.recall("Lisbon", top_k=10))
    finally:
        system.close()
    assert len(fake.models) == 2
    assert "The user is vegetarian." in recalled
    assert "weather" not in recalled


def test_shipped_arm_reports_a_reply_it_drops_as_dropped(tmp_path: Path):
    """HEAMS counts "dropped" as a write blocked on purpose, not a failed one."""
    system = skink_memory_plugin.create(_shipped(), MemoryRuntimeContext(storage_dir=tmp_path))
    try:
        system._priming = True
        result = system._retain_impl("Try the risotto.", {"role": "assistant"})
    finally:
        system._priming = False
        system.close()
    assert result.status == "dropped"


def test_shipped_arm_resumes_from_the_config_heams_saved():
    """HEAMS saves each run's config with its defaults filled in and reloads
    it to resume; the reloaded arm still runs the server's settings."""
    saved = _shipped().model_dump(mode="json")
    assert SkinkMemoryConfig.model_validate(saved).to_engine_config().model_dump() == (
        _shipped().to_engine_config().model_dump()
    )


def test_shipped_arm_reaches_its_model_from_heams_event_loop(tmp_path: Path, monkeypatch):
    """HEAMS runs the agent's memory tools on its own event loop, where
    any_llm's sync API refuses to run unless told it may."""
    import asyncio

    import any_llm
    from any_llm.utils.aio import run_async_in_sync

    fake = _FakeModel()

    def completion(*, allow_running_loop: bool = False, **kwargs):
        async def answer():
            return fake(**kwargs)

        return run_async_in_sync(answer(), allow_running_loop=allow_running_loop)

    monkeypatch.setattr(any_llm, "completion", completion)
    system = skink_memory_plugin.create(_shipped(), MemoryRuntimeContext(storage_dir=tmp_path))

    async def agent_saves():
        system.retain("The user said they are vegetarian.")

    try:
        asyncio.run(agent_saves())
        recalled = [_content(hit) for hit in system.recall("diet", top_k=10)]
    finally:
        system.close()
    assert fake.models == [STAND_IN]
    assert recalled == ["The user is vegetarian."]
