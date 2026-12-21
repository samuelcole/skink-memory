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
    assert set(arms) == {
        "milamem",
        "skink_memory",
        "skink_memory_governed",
        "skink_memory_governed_retention",
        "skink_memory_shipped",
    }
    plain = arms["skink_memory"]["backend_config"]
    governed = arms["skink_memory_governed"]["backend_config"]
    assert {**governed, "name": plain["name"]} == plain
    assert "privacy_config" not in arms["skink_memory"]
    assert "privacy_config" in arms["skink_memory_governed"]


def test_skink_memory_engine_gets_every_milamem_setting(arms):
    """Every setting, defaults included. skink-memory's keep-judge has no
    MilaMem counterpart, and is off."""
    stock = StockMilaMemConfig.model_validate(arms["milamem"]["backend_config"]).model_dump()
    catalog = discover_memory_plugins()
    ours = catalog.validate_config(arms["skink_memory"]["backend_config"]).to_engine_config().model_dump()
    assert ours.pop("keep_judge")["enabled"] is False
    assert set(ours) == set(stock)
    for field in stock:
        if field in ("type", "name"):
            continue
        assert ours[field] == stock[field], field


def test_shipped_arm_thinks_with_the_agents_model(arms):
    """In Skink, memory asks the app's model, the agent's own. Every agent of
    MilaMem's campaign runs the model MilaMem's memory thinks with, which
    answers for it here. Retention policy's agent is HEAMS's recall-only
    test agent, and isn't a campaign agent."""
    shipped = arms["skink_memory_shipped"]["backend_config"]
    assert set(shipped) == {"type", "name", "skink_shipped"}
    client = shipped["skink_shipped"]["client_model"]
    assert client == arms["milamem"]["backend_config"]["consolidation"]["llm_model"]
    agents = heams_report.checkout(*heams_report.heams_source()) / "configs" / "agents"
    for benchmark, agent, _smoke, _full in heams_report.BENCHMARKS:
        if agent.startswith("campaigns/"):
            assert yaml.safe_load((agents / agent).read_text())["model_id"] == client, benchmark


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
    for benchmark, (baseline, arm_runs) in run_files.items():
        assert [heams_report.experiment_name(path) for path in (baseline, *arm_runs)] == [
            f"{arm}_{benchmark}" for arm in ("milamem", "skink_memory", "skink_memory_governed", "skink_memory_shipped")
        ]
    for path in (p for baseline, arm_runs in run_files.values() for p in (baseline, *arm_runs)):
        run_config = resolve_run_config(path, output_dir=tmp_path / path.stem)
        executions = build_experiment_execution_configs(run_config)
        assert len(executions) == len(run_config.experiments) == 1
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


def test_summary_reads_runs_whose_text_holds_unicode_line_separators(tmp_path):
    """HEAMS writes runs.jsonl without escaping U+2028, which Evo-Memory's
    questions contain. Only "\\n" ends a record."""
    experiment = tmp_path / "results" / "skink_memory_evomemory_single_turn"
    experiment.mkdir(parents=True)
    record = {"answer": "one\u2028two\x85three", "system_metrics": {"total_cost": 0.5}}
    (experiment / "runs.jsonl").write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for _ in range(2)) + "\n", encoding="utf-8"
    )
    summary = heams_report.write_summary(tmp_path, tmp_path / "results", "c09771f", "smoke").read_text()
    assert "| 2 runs | $1.0000 |" in summary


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
    for results, name in ((baseline, "milamem_locomo"), (ours, "skink_memory_locomo"), (ours, "skink_memory_governed_locomo")):
        (results / name / name).mkdir(parents=True)
    (baseline / "milamem_locomo" / "milamem_locomo" / "runs.jsonl").write_text("{}\n")
    (ours / "skink_memory_locomo" / "skink_memory_locomo" / "runs.jsonl").write_text("{}\n")
    (ours / "skink_memory_locomo" / "run_config.yaml").write_text("")
    combined = tmp_path / "combined"
    heams_report.combine(combined, baseline, ours)
    heams_report.combine(combined, baseline, ours)  # rerunning replaces the links
    # The governed arm failed before recording a run; it is still listed.
    assert sorted(p.name for p in combined.iterdir()) == [
        "milamem_locomo", "skink_memory_governed_locomo", "skink_memory_locomo"
    ]
    assert (combined / "milamem_locomo").resolve() == (baseline / "milamem_locomo" / "milamem_locomo").resolve()


def test_summary_says_why_an_experiment_failed_before_running(tmp_path):
    results = tmp_path / "results"
    failed = results / "skink_memory_stale"
    failed.mkdir(parents=True)
    (failed / "run_status.json").write_text(json.dumps({"success": False, "error": "dataset gated"}))
    summary = heams_report.write_summary(
        tmp_path, results, "c09771f", "smoke", expected=["skink_memory_stale", "skink_memory_governed_stale"]
    ).read_text()
    assert "| skink_memory_stale | failed: dataset gated |" in summary
    assert "| skink_memory_governed_stale | not run |" in summary


IDENTITY = {"heams_commit": "c09771f", "run": "full-limit20"}


def claim(identity, *folders):
    heams_report.claim_folders(identity, list(folders))


def output(folder, clear=False):
    return (folder, heams_report.output_entry, clear, "--overwrite")


def baseline(folder, clear=False):
    return (folder, heams_report.baseline_entry, clear, "--rerun-baseline")


def test_a_folder_from_another_run_size_is_refused_until_cleared(tmp_path):
    out = tmp_path / "out"
    claim({**IDENTITY, "run": "full"}, output(out))
    (out / "results").mkdir()
    with pytest.raises(SystemExit, match="--overwrite"):
        claim(IDENTITY, output(out))
    assert (out / "results").is_dir()
    claim(IDENTITY, output(out, clear=True))
    assert not (out / "results").exists()
    (out / "results").mkdir()
    claim(IDENTITY, output(out))  # the same run resumes
    assert (out / "results").is_dir()


def test_files_this_tool_did_not_write_are_never_cleared(tmp_path):
    bare, marked = tmp_path / "bare", tmp_path / "marked"
    bare.mkdir()
    (bare / "notes.txt").write_text("keep me")
    claim({**IDENTITY, "run": "full"}, output(marked))
    (marked / "results").mkdir()
    (marked / "notes.txt").write_text("keep me too")
    for folder in (bare, marked):
        with pytest.raises(SystemExit, match="didn't write"):
            claim(IDENTITY, output(folder, clear=True))
        assert (folder / "notes.txt").exists()


def test_an_earlier_baseline_can_be_rerun(tmp_path):
    old = tmp_path / "baseline" / "locomo"
    old.mkdir(parents=True)
    (old / "run_config.20261220-053249-d24d4171.yaml").write_text("")
    with pytest.raises(SystemExit, match="--rerun-baseline"):
        claim(IDENTITY, baseline(tmp_path / "baseline"))
    claim(IDENTITY, baseline(tmp_path / "baseline", clear=True))
    assert not old.exists()


def test_nothing_is_cleared_when_any_folder_is_refused(tmp_path):
    out, base = tmp_path / "out", tmp_path / "base"
    claim({**IDENTITY, "run": "full"}, output(out), baseline(base))
    (out / "results").mkdir()
    (base / "stray.txt").write_text("")
    with pytest.raises(SystemExit):
        claim(IDENTITY, output(out, clear=True), baseline(base, clear=True))
    assert (out / "results").is_dir()


@pytest.mark.parametrize("inner", ["same", "inside"])
def test_output_and_baseline_folders_must_not_overlap(tmp_path, inner):
    out = tmp_path / "out"
    base = out if inner == "same" else out / "baseline"
    with pytest.raises(SystemExit):
        claim(IDENTITY, output(out), baseline(base))
