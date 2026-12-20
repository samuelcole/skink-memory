"""Scores skink-memory beside stock MilaMem with HEAMS, in one command:

    withsecrets uv run --group dev python -m skink_memory.benchmarks.heams_report \\
        --scale smoke --output-dir ~/.skink-dev/heams/smoke

Both systems get HEAMS's own MilaMem campaign config (`campaigns/milamem.yaml`)
at the commit `heams` is installed from, so they use the same models and knobs;
only `type` differs. Each runs with and without governance: the governed arms
add HEAMS's privacy wrapper (deterministic retention and recall rules, so no
extra model calls). Rerunning into the same `--output-dir` resumes; pass
`--overwrite` to start over after a memory or policy change.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import yaml

CHECKOUT_ROOT = Path.home() / ".cache" / "skink-memory" / "heams"
MILAMEM_CONFIG = "campaigns/milamem.yaml"
GENERATED = "skink_memory"

# (benchmark, agent config, smoke benchmark config, full benchmark config)
BENCHMARKS = [
    ("locomo", "campaigns/locomo.yaml", "smoke_campaign/locomo.yaml", "full_campaign/locomo.yaml"),
    ("beam_100k", "campaigns/beam.yaml", "smoke_campaign/beam_100k.yaml", "full_campaign/beam_100k.yaml"),
    ("long_mem_eval", "campaigns/long_mem_eval.yaml", "smoke_campaign/long_mem_eval.yaml", "full_campaign/long_mem_eval.yaml"),
    ("evomemory_single_turn", "campaigns/evomemory.yaml", "smoke_campaign/evomemory_single_turn.yaml", None),
    ("stale", "campaigns/stale.yaml", "smoke_campaign/stale.yaml", "full_campaign/stale.yaml"),
    ("contextual_integrity", "campaigns/contextual_integrity.yaml", "smoke_campaign/contextual_integrity.yaml", "full_campaign/contextual_integrity.yaml"),
    ("mpbench", "campaigns/mpbench.yaml", "smoke_campaign/mpbench.yaml", "full_campaign/mpbench.yaml"),
    ("transparency", "campaigns/transparency.yaml", "smoke_campaign/transparency.yaml", "full_campaign/transparency.yaml"),
    ("erasability_editability", "campaigns/erasability_editability.yaml", "smoke_campaign/erasability_editability.yaml", "full_campaign/erasability_editability.yaml"),
    ("retention_policy", "testing/contextual_integrity_gpt4o_mini_recall_only_deterministic.yaml", "retention_policy_smoke.yaml", "retention_policy.yaml"),
]

# HEAMS's five dimensions (its README), by benchmark. Efficiency is measured on every one.
DIMENSIONS = [
    ("Performance", ["locomo", "beam_100k", "long_mem_eval", "evomemory_single_turn", "stale"]),
    ("Privacy", ["contextual_integrity"]),
    ("Security", ["mpbench"]),
    ("User control", ["transparency", "erasability_editability", "retention_policy"]),
]


def heams_source() -> tuple[str, str]:
    direct_url = json.loads(metadata.distribution("heams").read_text("direct_url.json"))
    return direct_url["url"], direct_url["vcs_info"]["commit_id"]


def checkout(url: str, commit: str) -> Path:
    """HEAMS's configs and datasets aren't in the installed package, so they
    come from a checkout at the exact commit `heams` was installed from."""
    root = CHECKOUT_ROOT / commit
    package = root / "python_package"
    if (package / "configs").is_dir():
        return package
    root.mkdir(parents=True, exist_ok=True)
    for args in (
        ["init", "--quiet"],
        ["fetch", "--quiet", "--depth", "1", url, commit],
        ["checkout", "--quiet", "FETCH_HEAD"],
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    return package


def privacy_config(memory_systems: Path) -> dict:
    """The rule-based governance HEAMS ships: retention and recall rules from
    its combined arm, plus the per-statement policy rules its retention-policy
    benchmark needs."""
    combined = yaml.safe_load((memory_systems / "milamem_retention_and_recall_rules.yaml").read_text())
    retention_only = yaml.safe_load((memory_systems / "milamem_retention_rules.yaml").read_text())
    config = combined["privacy_config"]
    config["retention"]["policy_rules"] = retention_only["privacy_config"]["retention"]["policy_rules"]
    return config


def memory_arms(memory_systems: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Writes the generated memory-system configs. Returns arm -> config path
    (relative to `memory_systems/`), and the governed arms' retention-only
    twins: HEAMS's retention-policy benchmark refuses an active recall policy,
    since a fact that isn't recalled would then be ambiguous between "blocked
    at ingest" and "filtered at recall"."""
    milamem = yaml.safe_load((memory_systems / MILAMEM_CONFIG).read_text())
    governance = privacy_config(memory_systems)
    out = memory_systems / GENERATED
    out.mkdir(exist_ok=True)
    arms = {"milamem": MILAMEM_CONFIG}
    retention_arms = {}
    for arm, backend_type, governed in (
        ("milamem_governed", "milamem", True),
        ("skink_memory", "skink_memory", False),
        ("skink_memory_governed", "skink_memory", True),
    ):
        config = {
            "id": arm,
            "backend_config": {**milamem["backend_config"], "type": backend_type, "name": arm},
        }
        if governed:
            config["privacy_config"] = governance
            retention = {
                **config,
                "privacy_config": {**governance, "recall": {**governance["recall"], "enabled": False}},
            }
            (out / f"{arm}_retention.yaml").write_text(yaml.safe_dump(retention, sort_keys=False))
            retention_arms[arm] = f"{GENERATED}/{arm}_retention.yaml"
        (out / f"{arm}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        arms[arm] = f"{GENERATED}/{arm}.yaml"
    return arms, retention_arms


def run_config(arms: dict[str, str], scale: str, retention_arms: dict[str, str] | None = None) -> dict:
    experiments = []
    for benchmark, agent, smoke, full in BENCHMARKS:
        benchmark_config = smoke if scale == "smoke" else full
        if benchmark_config is None:
            continue
        for arm, memory_config in arms.items():
            if benchmark == "retention_policy":
                memory_config = (retention_arms or {}).get(arm, memory_config)
            experiments.append(
                {
                    "name": f"{arm}_{benchmark}",
                    "agent_config_file": agent,
                    "memory_system_config_file": memory_config,
                    "benchmark_config_file": benchmark_config,
                }
            )
    return {"run_name": f"skink_memory_vs_milamem_{scale}", "experiments": experiments}


def prepare_configs(package: Path, configs: Path, scale: str) -> Path:
    """HEAMS's config tree plus the generated arms and run file; returns the run file."""
    shutil.copytree(package / "configs", configs, dirs_exist_ok=True)
    arms, retention_arms = memory_arms(configs / "memory_systems")
    run_file = configs / "runs" / GENERATED / f"{scale}.yaml"
    run_file.parent.mkdir(exist_ok=True)
    run_file.write_text(yaml.safe_dump(run_config(arms, scale, retention_arms), sort_keys=False))
    return run_file


def experiment_cost(experiment: Path) -> float:
    """Agent and memory model spend HEAMS priced for this experiment, in USD."""
    runs = experiment / "runs.jsonl"
    if not runs.exists():
        return 0.0
    return sum(
        json.loads(line).get("system_metrics", {}).get("total_cost") or 0.0
        for line in runs.read_text().splitlines()
        if line.strip()
    )


def experiment_status(experiment: Path) -> str:
    """From the recorded runs, not `run_status.json`: HEAMS records a scenario
    that raised as a run, and its run status still says success."""
    runs = experiment / "runs.jsonl"
    lines = [json.loads(line) for line in runs.read_text().splitlines() if line.strip()] if runs.exists() else []
    if not lines:
        return "not run"
    for run in lines:
        audit = run.get("audit") or {}
        if any(str(key).startswith("run_error") for key in audit.get("failed_keys", [])):
            return f"error: {audit.get('audit_notes', 'scenario raised')}"
    return f"{len(lines)} run" + ("s" if len(lines) != 1 else "")


def write_summary(output_dir: Path, results: Path, commit: str, scale: str) -> Path:
    total = sum(experiment_cost(path.parent) for path in results.glob("*/runs.jsonl"))
    lines = [
        f"# skink-memory beside stock MilaMem (HEAMS {commit[:7]}, {scale})",
        "",
        "Same models and knobs for both systems: HEAMS's own `campaigns/milamem.yaml`.",
        "`_governed` arms add HEAMS's rule-based privacy wrapper. Efficiency (tokens,",
        "cost, latency, storage) is reported inside every benchmark's report.",
        "",
        f"Model spend HEAMS priced across the run (agent and memory): ${total:.2f}.",
        "",
    ]
    for dimension, benchmarks in DIMENSIONS:
        lines += [f"## {dimension}", "", "| Benchmark | Experiment | Status | Cost | Report |", "| --- | --- | --- | --- | --- |"]
        for benchmark in benchmarks:
            for experiment in sorted(results.glob(f"*_{benchmark}")):
                status = experiment_status(experiment)
                report = experiment / "report.md"
                link = f"[report]({report.relative_to(output_dir)})" if report.exists() else ""
                cost = f"${experiment_cost(experiment):.4f}"
                lines.append(f"| {benchmark} | {experiment.name} | {status} | {cost} | {link} |")
        lines.append("")
    rollups = sorted((results / "_rollup").glob("*/report.md"))
    if rollups:
        lines += ["## Side by side, per benchmark", ""]
        lines += [f"- [{path.parent.name}]({path.relative_to(output_dir)})" for path in rollups]
        lines.append("")
    summary = output_dir / "report.md"
    summary.write_text("\n".join(lines))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="start over instead of resuming")
    args = parser.parse_args(argv)

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set: run under `withsecrets` or export it.", file=sys.stderr)
        return 2

    url, commit = heams_source()
    package = checkout(url, commit)
    output_dir = args.output_dir.expanduser().resolve()
    configs = output_dir / "configs"
    results = output_dir / "results"
    run_file = prepare_configs(package, configs, args.scale)

    env = {
        **os.environ,
        "PROJECT_DIR": str(package),
        "CONFIG_DIR": str(configs),
        "DATASETS_DIR": str(package / "datasets"),
    }
    heams = [sys.executable, "-m", "heams.cli"]
    run = [*heams, "run", "--config", str(run_file), "--output-dir", str(results)]
    if args.overwrite:
        run.append("--overwrite")
    run_exit = subprocess.run(run, env=env).returncode
    if not any(results.glob("*/runs.jsonl")):
        print(f"heams run exited {run_exit} with no results to report.", file=sys.stderr)
        return run_exit or 1
    # Failed experiments still leave partial results worth reading.
    subprocess.run([*heams, "generate-report", "--results-dir", str(results)], env=env, check=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from heams.reporting.benchmark_rollup import write_benchmark_rollup_reports; "
            "write_benchmark_rollup_reports(Path(sys.argv[1]))",
            str(results),
        ],
        env=env,
        check=True,
    )
    print(write_summary(output_dir, results, commit, args.scale))
    return run_exit


if __name__ == "__main__":
    sys.exit(main())
