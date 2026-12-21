"""Scores skink-memory beside stock MilaMem with HEAMS, in one command:

    OPENAI_API_KEY=... uv run --group dev python -m skink_memory.benchmarks.heams_report \\
        --scale smoke --output-dir ~/.skink-dev/heams/smoke

MilaMem and the `skink_memory` arms get HEAMS's own MilaMem campaign config
(`campaigns/milamem.yaml`) at the commit `heams` is installed from, so they use
the same models and knobs; only `type` differs. skink-memory runs with and
without governance: the governed arm adds HEAMS's privacy wrapper (deterministic
retention and recall rules, so no extra model calls). The `skink_memory_shipped`
arm runs the server's own engine settings instead, with the agents' model
standing in for the app's, and stores only what the user typed.

Stock MilaMem is pinned, so its baseline runs once per HEAMS commit and scale,
into `--baseline-dir`, and later runs reuse it: HEAMS resumes a finished run
without redoing anything. Rerunning into the same `--output-dir` resumes too;
pass `--overwrite` to rerun skink-memory after a memory or policy change.

HEAMS runs one experiment at a time, so every experiment is its own HEAMS run.
Each benchmark runs its MilaMem baseline first, which also fetches and
prepares the dataset, then skink-memory's arms side by side; `--jobs`
benchmarks run at once. Benchmarks don't share datasets, so parallel runs never
prepare the same one.

An output or baseline folder belongs to one HEAMS commit and run size: reusing
it for another is refused, unless `--overwrite` (output) or `--rerun-baseline`
(baseline) clears it first.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

import yaml

CHECKOUT_ROOT = Path.home() / ".cache" / "skink-memory" / "heams"
BASELINE_ROOT = Path.home() / ".skink-dev" / "heams" / "baselines"
MILAMEM_CONFIG = "campaigns/milamem.yaml"
GENERATED = "skink_memory"
BASELINE_ARMS = {"milamem": MILAMEM_CONFIG}
SHIPPED_ARM = "skink_memory_shipped"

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
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head == commit:
            return package
        shutil.rmtree(root)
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
    arms = {}
    retention_arms = {}
    for arm, governed in (("skink_memory", False), ("skink_memory_governed", True)):
        config = {
            "id": arm,
            "backend_config": {**milamem["backend_config"], "type": "skink_memory", "name": arm},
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
    # SKK-424: skink-memory as Skink ships it. The app's model is the agent's
    # own; MilaMem's campaign thinks with its agents' model, which answers here.
    shipped = {
        "id": SHIPPED_ARM,
        "backend_config": {
            "type": "skink_memory",
            "name": SHIPPED_ARM,
            "skink_shipped": {"client_model": milamem["backend_config"]["consolidation"]["llm_model"]},
        },
    }
    (out / f"{SHIPPED_ARM}.yaml").write_text(yaml.safe_dump(shipped, sort_keys=False))
    arms[SHIPPED_ARM] = f"{GENERATED}/{SHIPPED_ARM}.yaml"
    return arms, retention_arms


def run_config(
    arms: dict[str, str],
    scale: str,
    run_name: str,
    retention_arms: dict[str, str] | None = None,
    only: str | None = None,
    benchmark_configs: dict[str, str] | None = None,
) -> dict:
    experiments = []
    for benchmark, agent, smoke, full in BENCHMARKS:
        benchmark_config = (benchmark_configs or {}).get(benchmark) or (smoke if scale == "smoke" else full)
        if benchmark_config is None or only not in (None, benchmark):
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
    return {"run_name": run_name, "experiments": experiments}


def benchmarks_for(scale: str, limit: int | None = None) -> list[str]:
    return [
        name for name, _, smoke, full in BENCHMARKS if (smoke if scale == "smoke" else full) or limit
    ]


def run_label(scale: str, limit: int | None = None) -> str:
    return f"{scale}-limit{limit}" if limit else scale


def limited_benchmarks(benchmarks: Path, limit: int) -> dict[str, str]:
    """Full benchmark configs capped at `limit` samples each, through HEAMS's
    own `limit` (Evo-Memory has no full config, so its smoke one is used).
    Retention policy is deterministic and costs nothing, so it runs in full."""
    out = benchmarks / GENERATED / f"limit{limit}"
    out.mkdir(parents=True, exist_ok=True)
    configs = {}
    for benchmark, _, smoke, full in BENCHMARKS:
        if benchmark == "retention_policy":
            continue
        config = yaml.safe_load((benchmarks / (full or smoke)).read_text())
        config["limit"] = limit
        if "limit_stimuli" in config:
            config["limit_stimuli"] = limit
        (out / f"{benchmark}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        configs[benchmark] = f"{GENERATED}/limit{limit}/{benchmark}.yaml"
    return configs


def prepare_configs(
    package: Path, configs: Path, scale: str, limit: int | None = None
) -> dict[str, tuple[Path, list[Path]]]:
    """HEAMS's config tree plus the generated arms; returns, per benchmark,
    its baseline run file and one run file per skink-memory arm. Each run
    holds a single experiment, named after it."""
    shutil.copytree(package / "configs", configs, dirs_exist_ok=True)
    arms, retention_arms = memory_arms(configs / "memory_systems")
    benchmark_configs = limited_benchmarks(configs / "benchmarks", limit) if limit else None
    label = run_label(scale, limit).replace("-", "_")
    runs = configs / "runs" / GENERATED
    runs.mkdir(exist_ok=True)
    files = {}
    for benchmark in benchmarks_for(scale, limit):
        baseline = runs / f"baseline_{label}_{benchmark}.yaml"
        baseline.write_text(
            yaml.safe_dump(
                run_config(
                    BASELINE_ARMS, scale, f"milamem_baseline_{label}_{benchmark}",
                    only=benchmark, benchmark_configs=benchmark_configs,
                ),
                sort_keys=False,
            )
        )
        arm_files = []
        for arm, path in arms.items():
            arm_file = runs / f"{label}_{arm}_{benchmark}.yaml"
            arm_file.write_text(
                yaml.safe_dump(
                    run_config(
                        {arm: path}, scale, f"{arm}_{label}_{benchmark}", retention_arms,
                        only=benchmark, benchmark_configs=benchmark_configs,
                    ),
                    sort_keys=False,
                )
            )
            arm_files.append(arm_file)
        files[benchmark] = (baseline, arm_files)
    return files


def experiment_name(run_file: Path) -> str:
    return yaml.safe_load(run_file.read_text())["experiments"][0]["name"]


IDENTITY = "heams_report.json"


def output_entry(path: Path) -> bool:
    """What this tool writes into an output folder."""
    return path.name in {"configs", "results", "logs", "combined", "report.md", "summary.md"}


def baseline_entry(path: Path) -> bool:
    """A HEAMS run folder, the only thing a baseline folder holds."""
    return path.is_dir() and not path.is_symlink() and any(path.glob("run_config.*.yaml"))


def claim_folders(identity: dict, folders: list[tuple[Path, Callable[[Path], bool], bool, str]]) -> None:
    """Each results folder holds one HEAMS commit and run size: HEAMS resumes
    whatever run a folder already holds and ignores the new run file, so a
    folder from another size would be reported as this one. `folders` is
    (folder, what this tool may have written there, clear, the flag that
    clears it). Every folder is checked before any is cleared, and a folder
    holding anything this tool didn't write is never cleared."""
    paths = [folder.resolve() for folder, *_ in folders]
    for a in paths:
        for b in paths:
            if a != b and (a in b.parents):
                raise SystemExit(f"{b} is inside {a}: give each results folder its own place.")
    if len(set(paths)) != len(paths):
        raise SystemExit("The output and baseline folders must differ.")
    to_clear = []
    for folder, own, clear, flag in folders:
        entries = [path for path in folder.iterdir() if path.name != IDENTITY] if folder.is_dir() else []
        marker = folder / IDENTITY
        held = json.loads(marker.read_text()) if marker.exists() else None
        if not entries or held == identity:
            continue
        foreign = sorted(path.name for path in entries if not own(path))
        if foreign:
            raise SystemExit(f"{folder} holds files this tool didn't write ({', '.join(foreign)}): use another folder.")
        if not clear:
            raise SystemExit(f"{folder} holds {held or 'another run'}, not {identity}: use another folder, or {flag} to clear it.")
        to_clear.append(folder)
    for folder in to_clear:
        shutil.rmtree(folder)
    for folder, *_ in folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / IDENTITY).write_text(json.dumps(identity))


def experiments_in(results: Path) -> list[Path]:
    """Experiment folders, each inside its own run folder, including ones
    that failed before recording a run."""
    if not results.is_dir():
        return []
    return sorted(
        path for path in results.glob("*/*") if path.is_dir() and path.name == path.parent.name
    )


def combine(combined: Path, *results_dirs: Path) -> None:
    """One folder of links to every experiment, so HEAMS's per-benchmark
    rollups put the baseline and skink-memory side by side."""
    shutil.rmtree(combined, ignore_errors=True)
    combined.mkdir(parents=True)
    for results in results_dirs:
        for experiment in experiments_in(results):
            (combined / experiment.name).symlink_to(experiment)


def read_runs(experiment: Path) -> list[dict]:
    """The experiment's recorded runs. Records end only at "\\n": HEAMS
    writes text such as U+2028 unescaped, and `splitlines` would cut a
    record there."""
    runs = experiment / "runs.jsonl"
    if not runs.exists():
        return []
    return [json.loads(line) for line in runs.read_text(encoding="utf-8").split("\n") if line.strip()]


def experiment_cost(experiment: Path) -> float:
    """Agent and memory model spend HEAMS priced for this experiment, in USD."""
    return sum(run.get("system_metrics", {}).get("total_cost") or 0.0 for run in read_runs(experiment))


def experiment_status(experiment: Path) -> str:
    """From the recorded runs first: HEAMS records a scenario that raised as a
    run, and its `run_status.json` still says success. An experiment that
    failed before running anything has only its run status to say why."""
    lines = read_runs(experiment)
    if not lines:
        status_file = experiment / "run_status.json"
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        if status.get("success") is False:
            return f"failed: {status.get('error', 'no reason recorded')}"
        return "not run"
    for run in lines:
        audit = run.get("audit") or {}
        if any(str(key).startswith("run_error") for key in audit.get("failed_keys", [])):
            return f"error: {audit.get('audit_notes', 'scenario raised')}"
    return f"{len(lines)} run" + ("s" if len(lines) != 1 else "")


def write_summary(
    output_dir: Path, results: Path, commit: str, scale: str, expected: list[str] | None = None
) -> Path:
    total = sum(experiment_cost(path.parent) for path in results.glob("*/runs.jsonl"))
    lines = [
        f"# skink-memory beside stock MilaMem (HEAMS {commit[:7]}, {scale})",
        "",
        "MilaMem, `skink_memory` and `skink_memory_governed` share HEAMS's own",
        "`campaigns/milamem.yaml`; the governed arm adds HEAMS's rule-based privacy wrapper.",
        "`skink_memory_shipped` runs the engine as Skink ships it: the server's settings,",
        "the agents' model in place of the app's, and only what the user typed, through the",
        "keep-judge. Efficiency (tokens, cost, latency, storage) is reported inside every",
        "benchmark's report.",
        "",
        f"Model spend HEAMS priced (agent and memory), MilaMem baseline included: ${total:.2f}.",
        "",
    ]
    for dimension, benchmarks in DIMENSIONS:
        lines += [f"## {dimension}", "", "| Benchmark | Experiment | Status | Cost | Report |", "| --- | --- | --- | --- | --- |"]
        for benchmark in benchmarks:
            names = {path.name for path in results.glob(f"*_{benchmark}")}
            names |= {name for name in expected or [] if name.endswith(f"_{benchmark}")}
            for experiment in sorted(results / name for name in names):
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
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        help="stock MilaMem's run, reused across runs (default: ~/.skink-dev/heams/baselines/<commit>/<scale>)",
    )
    parser.add_argument("--overwrite", action="store_true", help="rerun skink-memory instead of resuming")
    parser.add_argument(
        "--rerun-baseline", action="store_true", help="rerun the MilaMem baseline instead of reusing it"
    )
    parser.add_argument(
        "--limit", type=int, help="with --scale full, cap each benchmark at this many samples"
    )
    parser.add_argument("--jobs", type=int, default=5, help="benchmarks to run at once (default 5)")
    args = parser.parse_args(argv)
    if args.limit is not None and (args.scale != "full" or args.limit < 1):
        parser.error("--limit takes a positive number, with --scale full")

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        return 2

    url, commit = heams_source()
    package = checkout(url, commit)
    label = run_label(args.scale, args.limit)
    identity = {"heams_commit": commit, "run": label}
    output_dir = args.output_dir.expanduser().resolve()
    baseline_results = (args.baseline_dir or BASELINE_ROOT / commit / label).expanduser().resolve()
    claim_folders(
        identity,
        [
            (output_dir, output_entry, args.overwrite, "--overwrite"),
            (baseline_results, baseline_entry, args.rerun_baseline, "--rerun-baseline"),
        ],
    )
    configs = output_dir / "configs"
    results = output_dir / "results"
    run_files = prepare_configs(package, configs, args.scale, args.limit)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "PROJECT_DIR": str(package),
        "CONFIG_DIR": str(configs),
        "DATASETS_DIR": str(package / "datasets"),
    }
    heams = [sys.executable, "-m", "heams.cli"]

    def run_one(run_file: Path, results_dir: Path, overwrite: bool) -> int:
        name = experiment_name(run_file)
        run = [*heams, "run", "--config", str(run_file), "--output-dir", str(results_dir / name)]
        if overwrite:
            run.append("--overwrite")
        with (logs / f"{name}.log").open("a") as log:
            code = subprocess.run(run, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{name}: exited {code}", flush=True)
        return code

    def run_benchmark(benchmark: str) -> list[int]:
        baseline_run, arm_runs = run_files[benchmark]
        codes = [run_one(baseline_run, baseline_results, args.rerun_baseline)]
        with ThreadPoolExecutor(max_workers=len(arm_runs)) as arms:
            codes += arms.map(lambda arm_run: run_one(arm_run, results, args.overwrite), arm_runs)
        return codes

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        exits = [code for codes in pool.map(run_benchmark, run_files) for code in codes]
    run_exit = next((code for code in exits if code), 0)
    if not any((experiment / "runs.jsonl").exists() for experiment in experiments_in(results)):
        print(f"heams runs exited {run_exit} with no skink-memory results to report; see {logs}.", file=sys.stderr)
        return run_exit or 1
    # Failed experiments still leave partial results worth reading.
    for done in (baseline_results, results):
        for experiment in experiments_in(done):
            if (experiment / "runs.jsonl").exists():
                subprocess.run([*heams, "generate-report", "--results-dir", str(experiment.parent)], env=env)
    combined = output_dir / "combined"
    combine(combined, baseline_results, results)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from heams.reporting.benchmark_rollup import write_benchmark_rollup_reports; "
            "write_benchmark_rollup_reports(Path(sys.argv[1]))",
            str(combined),
        ],
        env=env,
        check=True,
    )
    expected = [experiment_name(path) for baseline, arms in run_files.values() for path in (baseline, *arms)]
    print(write_summary(output_dir, combined, commit, label, expected))
    return run_exit


if __name__ == "__main__":
    sys.exit(main())
