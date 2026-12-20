"""SKK-9: the generated HEAMS configs compare memory, not settings. Needs a
HEAMS checkout at the installed commit (fetched once into ~/.cache)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

pytest.importorskip("heams")
pytest.importorskip("heams_memory_privacy_wrapper")
from heams.memory_systems.plugins import discover_memory_plugins
from heams_memory_milamem.milamem import MilaMemConfig as StockMilaMemConfig

from skink_memory.benchmarks import heams_report


@pytest.fixture(scope="module")
def memory_systems(tmp_path_factory) -> Path:
    package = heams_report.checkout(*heams_report.heams_source())
    configs = tmp_path_factory.mktemp("configs")
    shutil.copytree(package / "configs" / "memory_systems", configs / "memory_systems")
    return configs / "memory_systems"


@pytest.fixture(scope="module")
def arms(memory_systems: Path) -> dict[str, dict]:
    paths, retention_paths = heams_report.memory_arms(memory_systems)
    paths = {**heams_report.BASELINE_ARMS, **paths}
    configs = {arm: yaml.safe_load((memory_systems / path).read_text()) for arm, path in paths.items()}
    configs.update(
        {f"{arm}_retention": yaml.safe_load((memory_systems / path).read_text()) for arm, path in retention_paths.items()}
    )
    return configs


def test_every_arm_validates_through_heams(arms):
    catalog = discover_memory_plugins()
    for arm, config in arms.items():
        backend = catalog.validate_config(config["backend_config"])
        if arm.startswith("skink_memory"):
            backend.to_engine_config()
        if "privacy_config" in config:
            catalog.wrapper("privacy_config").config_model.model_validate(config["privacy_config"])


def test_governance_is_the_only_difference_between_skink_memory_arms(arms):
    assert set(arms) == {"milamem", "skink_memory", "skink_memory_governed", "skink_memory_governed_retention"}
    plain = arms["skink_memory"]["backend_config"]
    governed = arms["skink_memory_governed"]["backend_config"]
    assert {**governed, "name": plain["name"]} == plain
    assert "privacy_config" not in arms["skink_memory"]
    assert "privacy_config" in arms["skink_memory_governed"]


def test_skink_memory_engine_gets_every_milamem_setting(arms):
    stock = StockMilaMemConfig.model_validate(arms["milamem"]["backend_config"]).model_dump()
    catalog = discover_memory_plugins()
    ours = catalog.validate_config(arms["skink_memory"]["backend_config"]).to_engine_config().model_dump()
    for field in arms["milamem"]["backend_config"]:
        if field in ("type", "name"):
            continue
        assert ours[field] == stock[field], field


def test_retention_twins_only_turn_the_recall_policy_off(arms):
    governed, twin = arms["skink_memory_governed"], arms["skink_memory_governed_retention"]
    assert twin["privacy_config"]["recall"]["enabled"] is False
    assert twin["privacy_config"]["retention"]["policy_rules"]
    assert {**twin["privacy_config"], "recall": governed["privacy_config"]["recall"]} == governed["privacy_config"]
    assert twin["backend_config"] == governed["backend_config"]


def test_both_scales_pair_every_benchmark_with_every_arm():
    paths = {arm: f"{arm}.yaml" for arm in ("skink_memory", "skink_memory_governed")}
    for scale in ("smoke", "full"):
        experiments = heams_report.run_config(paths, scale, "run")["experiments"]
        benchmarks = {e["benchmark_config_file"] for e in experiments}
        for benchmark in benchmarks:
            used = {e["memory_system_config_file"] for e in experiments if e["benchmark_config_file"] == benchmark}
            assert used == set(paths.values()), benchmark


@pytest.mark.parametrize(("scale", "limit"), [("smoke", None), ("full", None), ("full", 20)])
def test_heams_accepts_every_experiment_before_running(scale, limit, tmp_path, monkeypatch):
    """HEAMS's own setup-time validation, offline: a run it would refuse
    before the first model call fails here instead."""
    from heams.orchestration.run_config import resolve_run_config
    from heams.orchestration.run_orchestration import build_experiment_execution_configs
    from heams.utils.settings import settings

    package = heams_report.checkout(*heams_report.heams_source())
    configs = tmp_path / "configs"
    run_files = heams_report.prepare_configs(package, configs, scale, limit)
    assert list(run_files) == heams_report.benchmarks_for(scale, limit)
    monkeypatch.setattr(settings, "config_dir", configs)
    monkeypatch.setattr(settings, "project_dir", package)
    monkeypatch.setattr(settings, "datasets_dir", package / "datasets")
    names = []
    for benchmark, (baseline, run_file) in run_files.items():
        experiments = yaml.safe_load(baseline.read_text())["experiments"] + yaml.safe_load(run_file.read_text())["experiments"]
        assert {e["name"] for e in experiments} == {f"{arm}_{benchmark}" for arm in ("milamem", "skink_memory", "skink_memory_governed")}
    for path in (p for pair in run_files.values() for p in pair):
        run_config = resolve_run_config(path, output_dir=tmp_path / path.stem)
        executions = build_experiment_execution_configs(run_config)
        assert len(executions) == len(run_config.experiments)
        names += [e.name for e in run_config.experiments]
        if limit:
            for execution in executions:
                benchmark = execution.benchmark_config
                expected = None if benchmark.type == "retention_policy" else limit
                assert getattr(benchmark, "limit", None) == expected, execution.experiment_name
    assert len(names) == len(set(names))
    assert {n for n in names if n.startswith("milamem_")} and not any("milamem_governed" in n for n in names)


def test_summary_totals_the_cost_heams_priced(tmp_path):
    results = tmp_path / "results"
    for name, costs in {"milamem_locomo": [0.25, 0.5], "skink_memory_locomo": [1.0]}.items():
        experiment = results / name
        experiment.mkdir(parents=True)
        (experiment / "runs.jsonl").write_text(
            "\n".join(json.dumps({"system_metrics": {"total_cost": cost}}) for cost in costs) + "\n"
        )
    summary = heams_report.write_summary(tmp_path, results, "c09771f", "smoke").read_text()
    assert "$1.75" in summary
    assert "| locomo | milamem_locomo | 2 runs | $0.7500 |" in summary


def test_summary_shows_a_scenario_that_raised(tmp_path):
    """HEAMS records a scenario that raised as a run, and its run_status.json
    still says success; the summary must not."""
    experiment = tmp_path / "results" / "skink_memory_locomo"
    experiment.mkdir(parents=True)
    (experiment / "run_status.json").write_text(json.dumps({"success": True}))
    audit = {"failed_keys": ["run_error: AttributeError"], "audit_notes": "Scenario raised: boom"}
    (experiment / "runs.jsonl").write_text(json.dumps({"audit": audit, "system_metrics": {"total_cost": 0.0}}) + "\n")
    summary = heams_report.write_summary(tmp_path, tmp_path / "results", "c09771f", "smoke").read_text()
    assert "| skink_memory_locomo | error: Scenario raised: boom |" in summary


def test_combine_links_baseline_and_skink_memory_side_by_side(tmp_path):
    baseline, ours = tmp_path / "baseline", tmp_path / "ours"
    for results, name in ((baseline, "milamem_locomo"), (ours, "skink_memory_locomo"), (ours, "half_started")):
        (results / "locomo" / name).mkdir(parents=True)
    (baseline / "locomo" / "milamem_locomo" / "runs.jsonl").write_text("{}\n")
    (ours / "locomo" / "skink_memory_locomo" / "runs.jsonl").write_text("{}\n")
    combined = tmp_path / "combined"
    heams_report.combine(combined, baseline, ours)
    heams_report.combine(combined, baseline, ours)  # rerunning replaces the links
    assert sorted(p.name for p in combined.iterdir()) == ["milamem_locomo", "skink_memory_locomo"]
    assert (combined / "milamem_locomo").resolve() == (baseline / "locomo" / "milamem_locomo").resolve()
